from ultralytics import YOLO

model = YOLO("yolo26n-obb.pt")  ## troquei da v8 para a 26 obb

# 2. Inicia o treinamento com os ajustes de aquecimento
model.train(
    data='galaxy_data.yaml',
    epochs=170,           # Aumentamos de 150 para 170
    imgsz=640,
    device=0,
    warmup_epochs=10,     #  10 épocas para a camada customizada se ajustar
    optimizer='auto',     # Deixe o YOLO escolher o melhor otimizador
    cos_lr=True,           # Melhora a convergência final
    cls=2.0,               
    plots=True,           # Gera os arquivos val_batch para você analisar
    show_labels=True,          # Mantém o texto ("galaxy") visível nas caixas
    cache = True,
    mosaic=0.0,
    mixup=0.0,
    flipud=0.5,      
    degrees=90.0,
)

metrics = model.val(iou=0.4)
