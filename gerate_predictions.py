
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("Iniciando a geração de predições para a mineração...")

# Carrega o modelo com os melhores pesos obtidos neste treino
best_model = YOLO("runs/obb/train-3/weights/best.pt")

# Executa a inferência nas imagens de validação e salva os .txt
predict_results = best_model.predict(
    source="data/processed/stamps/images/validation/",
    save_txt=True,
    save_conf=True,
    conf=0.50,       # Ignora predições com menos de 50% de certeza
    device=DEVICE,
)

print("Arquivos .txt (Lista B) gerados com sucesso em runs/obb/predict*/labels/")
