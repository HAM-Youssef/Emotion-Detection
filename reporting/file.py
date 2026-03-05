import os
import pandas as pd
from tqdm import tqdm
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset


base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(base_dir, ".."))  
data_dir = os.path.join(parent_dir, "DATASET")  
ref_data_path = os.path.join(data_dir, "ref_data.csv")
prod_data_path = os.path.join(data_dir, "prod_data.csv")

evidently_workspace = os.path.join(base_dir, "evidently_workspace", "projects", "default_project")
os.makedirs(evidently_workspace, exist_ok=True) 

dashboard_output = os.path.join(evidently_workspace, "dashboard.html")

print("Chargement des données...")
ref_data = pd.read_csv(ref_data_path)
prod_data = pd.read_csv(prod_data_path)
print("Données chargées avec succès.")

if "features" not in ref_data.columns or "features" not in prod_data.columns:
    raise ValueError("Les colonnes 'features' doivent être présentes dans les deux fichiers.")
if "target" not in ref_data.columns or "target" not in prod_data.columns:
    raise ValueError("Les colonnes 'target' doivent être présentes dans les deux fichiers.")

print("Conversion des colonnes 'features'...")
def clean_and_convert_features(features_column):
    return features_column.apply(
        lambda x: list(map(float, x.strip("[]").split(","))) if isinstance(x, str) else None
    )

ref_data["features"] = clean_and_convert_features(ref_data["features"])
prod_data["features"] = clean_and_convert_features(prod_data["features"])

if ref_data["features"].isnull().any() or prod_data["features"].isnull().any():
    raise ValueError("Certaines valeurs dans les colonnes 'features' sont manquantes ou mal formatées.")

print("Conversion des listes en colonnes distinctes...")
ref_features = pd.DataFrame(ref_data["features"].tolist(), columns=[f"feature_{i}" for i in range(len(ref_data["features"].iloc[0]))])
prod_features = pd.DataFrame(prod_data["features"].tolist(), columns=[f"feature_{i}" for i in range(len(prod_data["features"].iloc[0]))])

ref_data = pd.concat([ref_data.drop(columns=["features"]), ref_features], axis=1)
prod_data = pd.concat([prod_data.drop(columns=["features"]), prod_features], axis=1)
print("Conversion en colonnes terminée.")

print("Configuration des métriques Evidently...")
column_mapping = ColumnMapping(
    target="target", 
    prediction=None,  
    numerical_features=[f"feature_{i}" for i in range(ref_features.shape[1])], 
)
print("Configuration Evidently terminée.")

try:
    print("Génération du rapport Evidently...")
    report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])

    with tqdm(total=100, desc="Progression", unit="%") as pbar:
        report.run(reference_data=ref_data, current_data=prod_data, column_mapping=column_mapping)
        pbar.update(100) 

    print("Rapport généré avec succès.")
    print("Enregistrement du rapport en cours...")
    report.save_html(dashboard_output)
    print(f"Tableau Evidently généré avec succès : {dashboard_output}")
except Exception as e:
    raise RuntimeError(f"Erreur lors de la génération du rapport Evidently : {str(e)}")
