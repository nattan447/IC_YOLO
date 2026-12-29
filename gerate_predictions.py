
import glob
import os
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEFAULT_WEIGHTS = "runs/obb/train-3/weights/best.pt"
SOURCE_DIR = "data/processed/stamps/images/validation/"


def resolver_pesos(caminho_padrao=DEFAULT_WEIGHTS):
    if os.path.exists(caminho_padrao):
        return caminho_padrao
    candidatos = glob.glob("runs/obb/train*/weights/best.pt")
    if candidatos:
        mais_recente = max(candidatos, key=os.path.getmtime)
        print(f"Aviso: '{caminho_padrao}' não encontrado. Usando peso mais recente: '{mais_recente}'")
        return mais_recente
    raise FileNotFoundError(
        "Nenhum peso treinado encontrado em 'runs/obb/train*/weights/best.pt'. "
        "Execute 'python train.py' antes de gerar predições."
    )


if not os.path.isdir(SOURCE_DIR) or not os.listdir(SOURCE_DIR):
    raise FileNotFoundError(
        f"Diretório de imagens '{SOURCE_DIR}' está vazio ou não existe. "
        "Execute 'python data_processing.py' antes de gerar predições."
    )

weights_path = resolver_pesos()
print(f"Iniciando a geração de predições para a mineração usando '{weights_path}'...")

# Carrega o modelo com os melhores pesos obtidos no treino
best_model = YOLO(weights_path)

# Executa a inferência nas imagens de validação e salva os .txt
predict_results = best_model.predict(
    source=SOURCE_DIR,
    save_txt=True,
    save_conf=True,
    conf=0.50,       # Ignora predições com menos de 50% de certeza
    device=DEVICE,
)

save_dir = predict_results[0].save_dir if predict_results else "runs/obb/predict*"
print(f"Arquivos .txt (Lista B) gerados com sucesso em {save_dir}/labels/")
