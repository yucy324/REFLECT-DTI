import os
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
import esm
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import Descriptors, Lipinski, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ESM_MODEL = "esm2_t12_35M_UR50D"
ESM_LAYER = 12


def get_esm_model(feature_device):
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    device = torch.device(feature_device)
    return (model.eval().to(device), alphabet.get_batch_converter(), device)


class DrugTargetDataset(Dataset):

    def __init__(
        self,
        data_dir,
        split="train",
        feature_dim=1024,
        feature_device="cpu",
        feature_cache=None,
    ):
        self.data_dir = data_dir
        self.split = split
        self.feature_dim = feature_dim
        self.feature_device = feature_device
        self.feature_cache = (
            Path(feature_cache)
            if feature_cache is not None
            else Path(os.getenv("REFLECT_FEATURE_CACHE", "cache/esm"))
        )
        split_dir = os.path.join(data_dir, split).replace("\\", "/")
        self.samples_path = os.path.join(split_dir, "samples.csv").replace("\\", "/")
        entity_dir = (
            data_dir
            if all(
                os.path.isfile(os.path.join(data_dir, name))
                for name in ("smiles.csv", "sequence.csv")
            )
            else split_dir
        )
        self.smiles_path = os.path.join(entity_dir, "smiles.csv").replace("\\", "/")
        self.sequence_path = os.path.join(entity_dir, "sequence.csv").replace("\\", "/")
        print(f"load dataset - directory: {split_dir}")
        print(f"samples file: {self.samples_path}")
        print(f"SMILES file: {self.smiles_path}")
        print(f"sequence file: {self.sequence_path}")
        self.samples_df = pd.read_csv(self.samples_path)
        self.smiles_df = pd.read_csv(self.smiles_path)
        self.sequence_df = pd.read_csv(self.sequence_path)
        labels = self.samples_df["interactions"]
        if set(labels) != {0, 1}:
            raise ValueError(f"Expected both binary labels in {self.samples_path}")
        self.interactions = labels.to_numpy(dtype=np.int64)
        self._create_features()
        print(
            f"loaded {split} dataset: {len(self.interactions)} samples, feature dimension: {self.features.shape[1]}"
        )
        print(
            f"feature statistics: mean={torch.mean(self.features).item():.4f}, std={torch.std(self.features).item():.4f}"
        )
        print(f"label distribution: {torch.bincount(self.labels).tolist()}")

    def _create_features(self):
        self.smiles_strings = self.resolve_entities("smiles", self.smiles_df)
        self.sequence_strings = self.resolve_entities("sequence", self.sequence_df)
        self.drug_features = self._generate_drug_features(self.smiles_strings)
        self.target_features = self._generate_target_features(self.sequence_strings)
        self.features = np.concatenate([self.drug_features, self.target_features], axis=1)
        self.features = torch.FloatTensor(self.features)
        self.labels = torch.LongTensor(self.interactions)

    def resolve_entities(self, field, table):
        indices = self.samples_df[field].to_numpy()
        if indices.dtype.kind not in "iu" or (indices < 0).any():
            raise ValueError(f"Invalid {field} row index in {self.samples_path}")
        values = table[field].iloc[indices]
        if values.isna().any() or values.str.strip().eq("").any():
            raise ValueError(f"Missing {field} in {self.samples_path}")
        return values.tolist()

    def _generate_drug_features(self, smiles_list):
        print("using RDKit to generate drug features...")
        drug_dim = self.feature_dim // 2
        smiles_list = [value if isinstance(value, str) else "" for value in smiles_list]
        unique_smiles, inverse = np.unique(smiles_list, return_inverse=True)
        features = np.zeros((len(unique_smiles), drug_dim))
        fingerprint = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=min(1024, drug_dim // 2)
        )
        invalid_count = 0
        for i, smiles in enumerate(tqdm(unique_smiles, desc="processing unique molecules")):
            mol = Chem.MolFromSmiles(smiles) if smiles else None
            if mol is None:
                invalid_count += 1
                continue
            try:
                morgan_fp = fingerprint.GetFingerprint(mol)
                morgan_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(morgan_fp, morgan_features)
                maccs_fp = MACCSkeys.GenMACCSKeys(mol)
                maccs_features = np.zeros((1,))
                DataStructs.ConvertToNumpyArray(maccs_fp, maccs_features)
                descriptors = []
                descriptors.append(Descriptors.MolWt(mol))
                descriptors.append(Descriptors.MolLogP(mol))
                descriptors.append(Descriptors.TPSA(mol))
                descriptors.append(Lipinski.NumHDonors(mol))
                descriptors.append(Lipinski.NumHAcceptors(mol))
                descriptors.append(Descriptors.NumRotatableBonds(mol))
                descriptors.append(Descriptors.NumAromaticRings(mol))
                descriptors.append(Descriptors.NumAliphaticHeterocycles(mol))
                descriptors.append(Descriptors.NumSaturatedRings(mol))
                descriptors.append(Descriptors.NumHeteroatoms(mol))
                descriptors.append(mol.GetNumHeavyAtoms())
                descriptors.append(mol.GetNumAtoms())
                descriptors = np.array(descriptors)
                descriptors = (descriptors - np.mean(descriptors)) / (np.std(descriptors) + 1e-08)
                all_features = np.concatenate([morgan_features, maccs_features, descriptors])
                if len(all_features) > drug_dim:
                    all_features = all_features[:drug_dim]
                elif len(all_features) < drug_dim:
                    padding = np.zeros(drug_dim - len(all_features))
                    all_features = np.concatenate([all_features, padding])
                features[i] = all_features
            except (ValueError, RuntimeError):
                invalid_count += 1
        if invalid_count:
            warnings.warn(f"{invalid_count} unique molecules received zero features", stacklevel=2)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features[inverse]

    def _generate_target_features(self, sequences):
        target_dim = self.feature_dim // 2
        cache = self.feature_cache / ESM_MODEL
        cache.mkdir(parents=True, exist_ok=True)
        unique, inverse = np.unique(sequences, return_inverse=True)
        features = np.zeros((len(unique), target_dim))
        pending = []
        for i, sequence in enumerate(unique):
            digest = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
            path = cache / f"seq_{digest}.npy"
            try:
                features[i] = np.load(path)
            except (OSError, ValueError):
                pending.append((i, sequence, path))

        if pending:
            model, convert, device = get_esm_model(self.feature_device)
            with torch.no_grad():
                for i, sequence, path in tqdm(pending, desc="encoding proteins"):
                    _, strings, tokens = convert([("protein", sequence)])
                    result = model(
                        tokens.to(device), repr_layers=[ESM_LAYER], return_contacts=False
                    )
                    residues = result["representations"][ESM_LAYER][0, 1 : len(strings[0]) + 1]
                    embedding = residues.mean(0).cpu().numpy()[:target_dim]
                    features[i, : len(embedding)] = embedding
                    np.save(path, features[i])
        return np.nan_to_num(features[inverse], nan=0.0, posinf=0.0, neginf=0.0)

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx):
        return (self.features[idx], self.labels[idx])
