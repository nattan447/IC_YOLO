import os
import glob
from shapely.geometry import Polygon

# ==========================================
# 1. DEFINIÇÃO DOS DIRETÓRIOS
# ==========================================
# Ajuste os caminhos conforme a estrutura do seu projeto
DIR_GABARITO = "data/processed/stamps/labels/validation/" # Lista A (Originais)
DIR_PREDICOES = "runs/obb/predict-4/labels/"           # Lista B (Gerados pelo YOLO)

# Limiar de interseção. Se a sobreposição for menor que 10%, consideramos Falso Positivo.
IOU_THRESHOLD = 0.1  

def extrair_poligono(linha, is_pred=False):
    """Transforma uma linha do TXT do YOLO OBB em um polígono do Shapely."""
    valores = list(map(float, linha.strip().split()))
    
    # Ignora o ID da classe (índice 0)
    coords = valores[1:9] 
    
    # O Shapely espera uma lista de tuplas [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    pontos = [(coords[i], coords[i+1]) for i in range(0, 8, 2)]
    return Polygon(pontos)

# ==========================================
# 2. LÓGICA DE CRUZAMENTO (IoU)
# ==========================================
arquivos_pred = glob.glob(os.path.join(DIR_PREDICOES, "*.txt"))
falsos_positivos_encontrados = 0

print(f"Analisando {len(arquivos_pred)} imagens preditas...")

for txt_pred in arquivos_pred:
    nome_arquivo = os.path.basename(txt_pred)
    txt_gabarito = os.path.join(DIR_GABARITO, nome_arquivo)
    
    # Se a imagem original não tinha label (espaço vazio) e o modelo achou algo,
    # TODAS as predições aqui são falsos positivos crassos.
    poligonos_reais = []
    if os.path.exists(txt_gabarito):
        with open(txt_gabarito, 'r') as f:
            for linha in f:
                poligonos_reais.append(extrair_poligono(linha))

    # Analisa as predições
    falsos_positivos_nesta_imagem = []
    
    with open(txt_pred, 'r') as f:
        for linha in f:
            poly_pred = extrair_poligono(linha, is_pred=True)
            teve_sobreposicao = False
            
            # Compara a predição com cada galáxia real da imagem
            for poly_real in poligonos_reais:
                # Calcula a área de interseção / área de união (IoU)
                intersecao = poly_pred.intersection(poly_real).area
                uniao = poly_pred.union(poly_real).area
                iou = intersecao / uniao if uniao > 0 else 0
                
                if iou > IOU_THRESHOLD:
                    teve_sobreposicao = True
                    break # Já sabemos que acertou alguma coisa, vamos para a próxima predição
            
            # Se não bateu com nada do gabarito, achamos o ruído!
            if not teve_sobreposicao:
                # Pegamos as coordenadas exatas e formatamos como Classe 2
                valores = linha.strip().split()
                # A predição tem a confiança no final (índice 9), descartamos ela para o treino
                coords_str = " ".join(valores[1:9])
                falsos_positivos_nesta_imagem.append(f"2 {coords_str}\n")
                falsos_positivos_encontrados += 1

    # ==========================================
    # 3. INJEÇÃO DOS DADOS NO DATASET ORIGINAL
    # ==========================================
    if falsos_positivos_nesta_imagem:
        os.makedirs(os.path.dirname(txt_gabarito), exist_ok=True)
        # Abre o txt original no modo 'a' (append) para não apagar as galáxias reais
        with open(txt_gabarito, 'a') as f:
            for fp in falsos_positivos_nesta_imagem:
                f.write(fp)

print(f"Concluído! {falsos_positivos_encontrados} falsos positivos foram injetados como classe 2 no seu dataset.")
