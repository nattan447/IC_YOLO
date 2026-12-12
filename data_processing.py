#!/usr/bin/env python
# coding: utf-8

# # Instalando as dependências necessárias                                           

# In[1]:


get_ipython().run_line_magic('pip', 'install astropy matplotlib numpy')
get_ipython().run_line_magic('pip', 'install opencv-python')


# # Importando as bibliotecas usadas

# In[2]:


from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from astropy.units import UnitsWarning
from astropy.visualization import make_lupton_rgb
import warnings
import matplotlib.patches as patches
import os
from pathlib import Path
import pandas as pd
import cv2
import torch


# # AUXILIARY FUNCTIONS

# In[3]:


def is_in_stamp(x0,x1,y0,y1,x,y):
        """
        Essa função verifica se um objeto com cordenadas (w1,w2,z1,z2) está completamente dentro de um stamp, com cordenadas dos extremos providênciadas
        Args:
            x0,x1,y0,y1: Cordenadas extremas do stamp
            x,y: cordenadas do centro do objeto
        Returns:
            True se estiver, senão False
        """
        if x0<=x<=x1  and y0<=y<=y1:
            return True
        return False
def is_there_galaxies_in_stamp(x0,x1,y0,y1,cat):
    """
    Essa função verifica se alguma galáxia Rex ou Dev do nosso catálogo está presente no stamp
    Args:
        x0,x1,y0,y1: cordenadas do nosso recorte
        cat: Catalogo filtrado
    Returns:
        true, se existir galáxia rex ou dev
        false, se não existir
    """
    thereis = False
    for  i in range(len(cat)):
        x = int(cat['bx'][i]) # cordenada x e y eo shape da galaxia i
        y = int(cat['by'][i])
        if (is_in_stamp(x0,x1,y0,y1,x,y)):
           thereis = True
    return thereis
    
    

def get_size_biggest_galaxy(cat):
    """
        dado o catalogo filtrado das galáxias, retorna o tamanho em pixeis da maior galáxia 
    """

    size_biggest_galaxy = cat["shape_r"][0]/0.262
    for i in range(len(cat)):
        sizeI = cat["shape_r"][i]/0.262 
        if sizeI>size_biggest_galaxy:
            size_biggest_galaxy = sizeI
    return size_biggest_galaxy
    

def define_class(obj_type):
    """Converte o tipo do objeto para a classe YOLO: 0 para PSF e 1 para Não-PSF."""
    if isinstance(obj_type, bytes):
        obj_type = obj_type.decode("utf-8")
    
    obj_type = str(obj_type).strip()
    if obj_type == "REX":
        return 0
    elif obj_type == "DEV":
        return 1
    else:
        raise ValueError(f"Tipo inválido recebido: {repr(obj_type)}")

def save_stamp_tiff(stamp,outdir,field,idObject):
    """
    Salva um stamp no diretório alvo com padrão tiff (aceita mais de 3 canais), no modelo: survey_dataRelease_field_idobjectStamp_type
    Args:
        stamp: imagem da stamp
        outdir: diretório alvo do stamp
        field: campo da imagem
        idObject: id do objeto central do stamp
        type: tipo do objeto
    """
    # Cria o diretório se não existir
    os.makedirs(outdir, exist_ok=True)
    # Monta o caminho completo
    filepath = os.path.join(outdir, f"legacy_dr10_{field}_{idObject}.tiff")
    # Salva o arquivo. O OpenCV lida com os 4 canais automaticamente.
    success = cv2.imwrite(filepath, stamp)
    if not success:
        print(f"Erro ao salvar: {filepath}")



def save_stamp_png(stamp,outdir,field,idObject):
    """
    Salva um stamp no diretório alvo, no modelo: survey_dataRelease_field_idobjectStamp_type
    Args:
        stamp: imagem da stamp
        outdir: diretório alvo do stamp
        field: campo da imagem
        idObject: id do objeto central do stamp
        type: tipo do objeto
    """
    plt.imsave(
        os.path.join(outdir, f"legacy_dr10_{field}_{idObject}.png"),
        stamp, cmap='gray'
    )

def write_file_bounding_boxes(field,outdir,idObject,bounding_boxes,w,h):
    """
    Escreve os dados da bounding box em um arquivo .txt, padronizado para o YOLO
    Args:
        field: nome do campo
        outdir: diretorio de destino
        idObject: id do objeto
        bounding_boxes: vetor das boundig boxes do campo
        w,h: lagruta e altura do recorte, respectivamente
    
    """
    with open(f"{outdir}/legacy_dr10_{field}_{idObject}.txt","w") as f:
        for box in bounding_boxes:
            class_id,height,width,x_center,y_center = box
            x_center /= w
            y_center /= h
            width /= w
            height /=h
            f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

def write_file_obb_labels(field, outdir, idObject, obb_boxes, w, h, pad_offset):
    """Escreve os 8 pontos normalizados para REX (0) ou DEV (1)."""
    os.makedirs(outdir, exist_ok=True)
    filepath = os.path.join(outdir, f"legacy_dr10_{field}_{idObject}.txt")
    
    with open(filepath, "w") as f:
        for box in obb_boxes:
            class_id, corners = box
            
            norm_pts = []
            for px, py in corners:
                norm_x = np.clip((px + pad_offset) / w, 0.0, 1.0)
                norm_y = np.clip((py + pad_offset) / h, 0.0, 1.0)
                norm_pts.extend([norm_x, norm_y])

            pts_str = " ".join([f"{val:.6f}" for val in norm_pts])
            f.write(f"{class_id} {pts_str}\n")

def balance_classes_cat(cat_original, prop=3):
    # 1. FILTRAGEM DE COLUNAS: Identifica apenas as colunas simples (1D)
    # Isso remove as colunas problemáticas como apflux, lc_flux, etc.
    colunas_simples = [name for name in cat_original.colnames if len(cat_original[name].shape) <= 1]
    # 2. CONVERSÃO LEVE: Converte para o Pandas apenas com as colunas permitidas
    # Criamos um índice temporário '_id_original' para rastrear as linhas
    df_pandas = cat_original[colunas_simples].to_pandas()
    
    df_pandas['_id_original'] = range(len(cat_original))
    
    # 3. Separar o catálogo por tipo usando o Pandas
    df_dev = df_pandas[df_pandas['type_clean'] == 'DEV']
    df_rex = df_pandas[df_pandas['type_clean'] == 'REX']
    # 4. Descobrir quantas REX podemos ter
    qtd_dev = len(df_dev)
    qtd_rex_maxima = int(qtd_dev * prop)
    # 5. Se houver mais REX do que o limite, fazemos o undersampling aleatório
    if len(df_rex) > qtd_rex_maxima:
        df_rex_filtrado = df_rex.sample(n=qtd_rex_maxima, random_state=42)
    else:
        df_rex_filtrado = df_rex
        
    # 6. Juntar as duas partes de volta no Pandas
    cat_balanceado_df = pd.concat([df_dev, df_rex_filtrado])
    # 7. Misturar o catálogo para os tipos ficarem espalhados
    cat_balanceado_df = cat_balanceado_df.sample(frac=1, random_state=42)
    
    # 8. O TRUQUE: Pegamos a lista de índices das linhas que sobreviveram ao corte
    indices_sobreviventes = cat_balanceado_df['_id_original'].tolist()
    
    # 9. RETORNO: Filtramos o catálogo ORIGINAL do Astropy (que mantém todas as colunas intactas)
    # usando apenas os índices das linhas selecionadas.
    return cat_original[indices_sobreviventes]


# In[4]:


# Mantemos as escalas físicas de calibração por banda
SCALES_ASTRONOMICA = {
    "u": 1.5,
    "g": 6.0,
    "r": 3.4,
    "i": 1.0,
    "z": 2.2,
}

def decals_multispectral(image, bands=["g", "r", "i", "z"], m=0.03, Q=20.0):
    """
    Versão adaptada para N-canais. Preserva a física do asinh do DECaLS,
    mas sem as inversões de eixos exclusivas para telas RGB.
    Shape de entrada esperado: (1, N_channels, H, W)
    """
    # 1. Alinha os canais para o fim: (1, H, W, N_channels) para aplicar as operações
    image = image.movedim(1, -1)
    
    # 2. Captura as escalas correspondentes na ordem exata das bandas informadas
    scales_list = [SCALES_ASTRONOMICA[b] for b in bands]
    scales = torch.tensor(scales_list, dtype=torch.float32).to(image.device)
    
    # 3. Calcula a Intensidade Média considerando todos os N canais
    # Multiplica cada canal pelo seu peso físico e adiciona o parâmetro 'm'
    scaled_image = torch.clamp(image * scales + m, min=0)
    I = torch.sum(scaled_image, dim=-1) / len(bands)
    
    # 4. Aplica a transformação asinh (Seno Hiperbólico)
    fI = torch.arcsinh(Q * I) / np.sqrt(Q)
    I += (I == 0.0) * 1e-6 # Evita divisão por zero
    
    # 5. Aplica o fator de escala de brilho de volta na imagem
    # O unsqueeze(-1) garante que o fator se espalhe por todos os N canais uniformemente
    image = scaled_image * (fI / I).unsqueeze(-1)
    image = torch.clamp(image, 0, 1)
    
    # 6. Devolve os canais para a posição original do PyTorch: (1, N_channels, H, W)
    return image.movedim(-1, 1)


def img_generator_multispectral(brickname, prefix, bands=["g", "r", "i", "z"]):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Carrega dinamicamente qualquer quantidade de bandas especificadas
    lista_matrizes = []
    for b in bands:
        path = f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-{b}.fits.fz"
        path_invar = f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-invvar-{b}.fits.fz"
        img_data = fits.getdata(path)
     
        img_data = np.nan_to_num(img_data, nan=0.0, posinf=0.0, neginf=0.0)

        lista_matrizes.append(img_data)
        
    # 2. Empilha no NumPy -> Shape: (N_bands, 3600, 3600)
    image_numpy = np.stack(lista_matrizes) 
    
    # 3. Transforma em Tensor e adiciona dimensão de Batch -> Shape: (1, N_bands, 3600, 3600)
    image_tensor = torch.from_numpy(image_numpy).unsqueeze(0).to(device=device, dtype=torch.float32)

    # 4. Processa os N canais de forma homogênea
    image_processed_tensor = decals_multispectral(image_tensor, bands=bands)

    # 5. Remove a dimensão de lote e joga os canais para o fim -> Shape: (3600, 3600, N_bands)
    image_processed_tensor = image_processed_tensor.squeeze(0).movedim(0, -1)
    
    # IMPORTANTE: Multiplicar por 255 se você REALMENTE precisa trabalhar em uint8 (8-bits)
    # Se o seu YOLO for configurado para float32, você poderia retornar direto o tensor convertido.
    image_8bits = (image_processed_tensor.clamp(0,1) * 255).to(dtype=torch.uint8, device="cpu").numpy()
    
    return image_8bits


# # MASCARAMENTO DE OBJETOS NÃO ALVOS DE DETECÇÃO 

# In[5]:


def mask_non_target_objects(
    img, full_cat, target_types=["REX", "DEV"], scale_factor=3.5
):
    """Mascara objetos não-alvo usando a parametrização elíptica trigonométrica do

    seu código e raio dinâmico por magnitude para estrelas.
    """
    masked_img = img.copy()
    h, w = img.shape[:2]

    # Canvas para desenhar as máscaras
    mask_canvas = np.zeros((h, w), dtype=np.uint8)

    # Filtra o catálogo para pegar tudo que NÃO é classe alvo
    is_target = np.isin(full_cat["type_clean"], target_types)
    non_target_cat = full_cat[~is_target]

    # Pontos para a equação paramétrica (gerados uma vez fora do loop)
    t = np.linspace(0, 2 * np.pi, 200)

    for row in non_target_cat:
        bx = float(row["bx"])
        by = float(row["by"])

        # Garante que o centro esteja dentro da imagem
        if not (0 <= bx < w and 0 <= by < h):
            continue

        obj_type = row["type_clean"]
        shape_r = row["shape_r"]
        flux_r = row["flux_r"]

        # 1. CALCULA A MAGNITUDE R
        if flux_r > 0:
            mag_r = 22.5 - 2.5 * np.log10(flux_r)
        else:
            mag_r = 99.0

        # 2. CASO PSF / ESTRELAS (Fontes Pontuais)
        if obj_type == "PSF" or shape_r == 0:
            if mag_r < 9.0:
                radius = 130
            elif mag_r < 11.0:
                radius = 85
            elif mag_r < 13.0:
                radius = 50
            elif mag_r < 15.0:
                radius = 28
            elif mag_r < 17.0:
                radius = 16
            else:
                radius = 8

            cv2.circle(
                mask_canvas, (int(bx), int(by)), int(radius), color=1, thickness=-1
            )

        # 3. CASO GALÁXIAS ESTENDIDAS (Sua Construção Paramétrica)
        else:
            shape_e1 = row["shape_e1"]
            shape_e2 = row["shape_e2"]

            # Módulo do coeficiente de elipticidade e ângulo theta
            e = np.sqrt(shape_e1**2 + shape_e2**2)
            theta = 0.5 * np.arctan2(shape_e2, shape_e1)

            # Ajuste dinâmico da escala pelo brilho da galáxia
            eff_scale = scale_factor
            if mag_r < 14.0:
                eff_scale = scale_factor * 2.0
            elif mag_r < 16.0:
                eff_scale = scale_factor * 1.4

            # Definição dos semieixos a e b baseados na sua fórmula
            # Se shape_r estiver disponível do catálogo, usamos ele convertido em pixels
            base_scale = (shape_r / 0.262) if shape_r > 0 else 2.0

            a = (1 - e) * base_scale * eff_scale
            b = (1 + e) * base_scale * eff_scale

            # Equação paramétrica da elipse
            x = a * np.cos(t)
            y = b * np.sin(t)

            # Rotação pelo ângulo theta
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            x_rot = x * cos_t - y * sin_t
            y_rot = x * sin_t + y * cos_t

            # Translação para as coordenadas reais (bx, by)
            x_ell = x_rot + bx
            y_ell = y_rot + by

            # Converte os pontos (X, Y) para o formato exigido pelo cv2.fillPoly
            pts = np.column_stack((x_ell, y_ell)).astype(np.int32)

            # Preenche o interior do polígono elíptico no canvas
            cv2.fillPoly(mask_canvas, [pts], color=1)

    # 4. SUBSTITUIÇÃO PELA MEDIANA DO CEU
    mask_bool = mask_canvas.astype(bool)

    for c in range(img.shape[2]):
        bg_pixels = img[~mask_bool, c]
        med_val = (
            np.median(bg_pixels)
            if len(bg_pixels) > 0
            else np.median(img[:, :, c])
        )
        masked_img[mask_bool, c] = med_val.astype(img.dtype)

    return masked_img


# # IMAGE PROCESSING FUNCTIONS

# In[6]:


def standardization(imgM):
    """
    Padroniza os pixeis de uma imagem, de modo que, media=0 e dp=1

    Args:
        imgM: matriz da imagem

    Retruns:
        Imagem padronizada
    """
    mean = imgM.mean()
    std = imgM.std()
    return (imgM-mean)/std

def asinh_transformation(flux_array, b_param):
    a = 1.08574
    asinh_mag = a*(np.arcsinh(flux_array / (2 *b_param)))
    return asinh_mag


def img_to_8bits(img):
    """
    Transforma a imagem para 8 bits usando percentis fixos (1% e 99.9%). Isso impede que o ruído de fundo 
    seja artificialmente amplificado em recortes vazios.
    """
    # Substitui NaNs por 0 para não quebrar o cálculo dos percentis
    img_limpa = np.nan_to_num(img, nan=0.0)
    vmin = np.percentile(img_limpa, 1.0)
    vmax = np.percentile(img_limpa, 99.9)    
    if vmax == vmin:  # Evita divisão por zero caso a imagem seja perfeitamente plana
        return np.zeros_like(img_limpa, dtype=np.uint8)
        
    img_norm = (img_limpa - vmin) / (vmax - vmin)
    # Garante que os valores fiquem estritamente entre 0 e 1 antes de converter para 255
    img_norm = np.clip(img_norm, 0, 1)
    img_255 = img_norm * 255
    return img_255.astype(np.uint8)


def field_to_mult_spectral(brickname,prefix):
    """
     Transforma a imagem do campo em uma img multiespectral usando os filtros R,Z,G e I
     Args:
         brickmame: nome do field
         prefix: prefixo do field
    returns:
        img com 4 canais
    """
    imgR = fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-r.fits.fz")
    imgI =  fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-i.fits.fz")
    imgG  =  fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-g.fits.fz")
    imgZ  =  fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-z.fits.fz")
    R = asinh_transformation(imgR,0.012)
    I = asinh_transformation(imgI,0.012) # alica a asihn transformation em todos campos
    G = asinh_transformation(imgG,0.012)
    Z = asinh_transformation(imgZ,0.012)

    # Rs = standardization(R)
    # Is = standardization(I) # padronização dos valores
    # Gs = standardization(G)
    # Zs = standardization(Z)

    mult_spectral = np.zeros((I.shape[0], I.shape[1], 4),dtype=np.uint8) # matriz dos multiespecrtal
    mult_spectral[:,:,0] = img_to_8bits(R) # Vermelho ( trasnforma os valores para 8 bits)
    mult_spectral[:,:,1] = img_to_8bits(I) # Verde
    mult_spectral[:,:,2] = img_to_8bits(G) # Azul
    mult_spectral[:,:,3] = img_to_8bits(Z) # n sei

    return mult_spectral

def field_to_rgb(brickname,prefix):
    """
     Transforma a imagem do campo em um RGB usando os filtros R,I,G
     Args:
         brickmame: nome do field
         prefix: prefixo do field
    returns:
        img rgb
    """
    imgR = fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-r.fits.fz")
    imgI =  fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-i.fits.fz")
    imgG  =  fits.getdata(f"./data/raw/images/dr10/south/{prefix}/{brickname}/legacysurvey-{brickname}-image-g.fits.fz")
    
    R = asinh_transformation(imgR,0.012)
    I = asinh_transformation(imgI,0.012) # alica a asihn transformation em todos campos
    G = asinh_transformation(imgG,0.012)
    # max_brilho = max(np.max(imgI), np.max(imgR), np.max(imgG))
    # min_brilho = min(np.min(imgI), np.min(imgR), np.min(imgG))

    # factor = max_brilho * 0.5 
    # rgb = make_lupton_rgb(
    # image_r=imgI,  # Atribui o Infravermelho ao Vermelho (mostra poeira/velhas estrelas)
    # image_g=imgR,  # Atribui o Vermelho ao Verde
    # image_b=imgG,  # Atribui o Verde ao Azul
    # stretch=10,      # Controla o contraste geral
    # Q=0.012              # Controla a saturação das cores das galáxias
    # )
    rgb = np.zeros((I.shape[0], I.shape[1], 3),dtype=np.uint8) # matriz dos rgbs
    rgb[:,:,0] = img_to_8bits(I) # Vermelho
    rgb[:,:,1] = img_to_8bits(R) # Verde
    rgb[:,:,2] = img_to_8bits(G) # Azul

    return rgb


# # gera_stamps
# ## Essa função gera os recortes do campo, de modo que um overlap, em pixeis, seja definido para que cada recorte inclua esse overlap como parte da imagem, assim, evitando o caso em que algum objeto é cortado ao meio por um recorte e não seja incluido no próximo.
# ## Para nosso experimento, foi utilizado um overlap de 72, pois, foi observado que nenhum objeto de interesse tem tamanho maior que 72 pixeis.

# In[7]:


def gera_stamps(img, size_cut, overlap, cat, field, goal, mode):
    y0 = 0
    i = 0
    y1 = size_cut
    height_img, width_img = img.shape[:2]
    channels = 4 # quantidade de canais
    # O tamanho final que o YOLO espera
    YOLO_SIZE = 640 
    # Calcula o deslocamento necessário para centralizar o recorte menor dentro do bloco de 640
    pad_offset = (YOLO_SIZE - size_cut) // 2 

    while(y1 <= width_img):
        x0 = 0
        x1 = size_cut        
        while(x1 <= height_img):
            if (x1 + (size_cut - overlap) > width_img) and (x0 < width_img - size_cut):
                x0 = width_img - size_cut 
                x1 = width_img            
                stamp = img[y0:y1, x0:x1] 
                
                # --- APLICANDO O PADDING NO STAMP DA BORDA ---
                stamp_padded = np.zeros((YOLO_SIZE, YOLO_SIZE,channels), dtype=img.dtype)
                stamp_padded[pad_offset:pad_offset+size_cut, pad_offset:pad_offset+size_cut] = stamp
                
                if (mode == "png"):
                    save_stamp_png(stamp_padded, f"data/processed/stamps/images/{goal}/", field, i) 
                else: 
                    save_stamp_tiff(stamp_padded, f"data/processed/stamps/images/{goal}/", field, i) 
                
                # Buscamos as coordenadas locais baseadas no corte menor (size_cut)
                # bounding_boxes = build_bounding_boxes_stamp(cat, x0, x1, y0, y1)
                
                bounding_boxes = build_obb_boxes_stamp(cat, x0, x1, y0, y1) #bounding boxes orientadas
                # RECALCULANDO PARA O PADDING: adicionamos o deslocamento nas caixas
                # para que o YOLO saiba que o objeto foi empurrado para o centro do bloco 640
                bounding_boxes_padded = []
                for bbox in bounding_boxes:
                    class_id,h,w, cx, cy = bbox
                    cx_new = (cx + pad_offset) 
                    cy_new = (cy + pad_offset) 
      
                    bounding_boxes_padded.append([class_id,h,w, cx_new, cy_new])

                # write_file_bounding_boxes(field, f"data/processed/stamps/labels/{goal}", i, bounding_boxes_padded, YOLO_SIZE, YOLO_SIZE)
                # Escreve os rótulos OBB (passando o pad_offset do recorte 640x640)
                write_file_obb_labels(
                    field, 
                    f"data/processed/stamps/labels/{goal}", 
                    i, 
                    bounding_boxes, 
                    YOLO_SIZE, 
                    YOLO_SIZE, 
                    pad_offset
                )
                
                i += 1
                break 

            stamp = img[y0:y1, x0:x1]
            
            # --- APLICANDO O PADDING NO STAMP NORMAL ---
            stamp_padded = np.zeros((YOLO_SIZE, YOLO_SIZE,channels), dtype=img.dtype)
            stamp_padded[pad_offset:pad_offset+size_cut, pad_offset:pad_offset+size_cut] = stamp
            
            if (mode == "png"):
                save_stamp_png(stamp_padded, f"data/processed/stamps/images/{goal}/", field, i) 
            else: 
                save_stamp_tiff(stamp_padded, f"data/processed/stamps/images/{goal}/", field, i) 
            
            bounding_boxes = build_bounding_boxes_stamp(cat, x0, x1, y0, y1) 
            
            # RECALCULANDO PARA O PADDING
            bounding_boxes_padded = []
            for bbox in bounding_boxes:
                class_id,h,w, cx, cy = bbox
                cx_new = (cx + pad_offset) 
                cy_new = (cy + pad_offset) 
  
                bounding_boxes_padded.append([class_id,h,w, cx_new, cy_new])

            write_file_bounding_boxes(field, f"data/processed/stamps/labels/{goal}", i, bounding_boxes_padded, YOLO_SIZE, YOLO_SIZE)
            
            x0 = x1 - overlap
            x1 = x0 + size_cut
            i += 1
            
        if (y1 + (size_cut - overlap) > height_img) and (y0 < height_img - size_cut): 
            y0 = height_img - size_cut
            y1 = height_img
            continue
        y0 = y1 - overlap
        y1 = y0 + size_cut
    return i    


# # BOUNDING BOX PROCESSING
# ## Para gerar as bounding boxes de cada recorte, utilizamos duas funções: gera_bounding_box e build_bounding_boxes_stamp.
# ## gera_bounding_box é uma função que dado o stamp e mais alguns dados do objeto detalhados no código, constrói a elipse que representa este objeto e, por fim, retorna o menor quadrado ou retângulo que possui a elipse inscrita dentro. Definimos o quadrado caso a magnitude do objeto passe de um limiar (galáxias menos brilhantes), assim, concertando alguns erros de angulação das elipses.
# ## build_bounding_boxes_stamp é uma função que gera todas bounding boxes das galáxias REX e DEV presentes no recorte, assim, armezenando e retornando os seguintes dados, visando o treinamento pelo YOLO: class_Id, altura, largura, cordenada do centro do objeto em relação a x e y.

# In[8]:


def gera_bounding_box(bx,by,shape_r,shape_e1,shape_e2,x0,y0,mag,pixscale=0.262):
    """
    Gera, no stamp, as cordenadas de uma bounding box para o objeto de interesse
    Args:
        bx,by: cordenadas do centro do objeto, na imagem do céu
        shape_r: shape_r do objeto
        shape_e1: shape_e1 do objeto
        shpae_e2: shape_e2 do objeto
        x0: cordenada horizontal de inicio do stamp
        y0: cordenada vertical de inicio do stamp
        snr: sinal ruido do objeto de interesse
    Returns:
        cordenas da caixa bounding box dentro do stamp
    """
    # Se o objeto for muito brilhante, a caixa cresce para pegar o halo
    e = np.sqrt(shape_e1**2 + shape_e2**2) # modulo do coeficiente de elipticidade( determina o grau de alongamento da elipse)
    theta = 0.5 * np.arctan2(shape_e2, shape_e1) # definição do ângulo da galáxia do eixo maior em relação ao eixo x do cartesiano


    base_scale = (shape_r/pixscale) if shape_r >= 1 else 10.0
    if base_scale>=10:
        base_scale = 10
    q = (1 - e) / (1 + e) # b/a  onde (b é o semieixo menor da elipse e a é o maior)
    a = (1-e)*10  #semieixo maior, multiplicado por um fator de escala
    b = (1+e)*10 # definição de b com base em q, multiĺicado por um fator de escala
    t = np.linspace(0, 2*np.pi, 200) #gerando os pontos da elipse
    x = a * np.cos(t)
    y = b * np.sin(t) ## x e y, equação paramétrica da elipse

    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x_rot = x * cos_t - y * sin_t
    y_rot = x * sin_t + y * cos_t # rotaciona theta graus a elipse 
    x_ell = x_rot + bx 
    y_ell = y_rot + by #translada a elipse para o centro da galaxia, já que ela estáva centrada na origem do plano cartesioano
    # recorta a  boundinbox (retangulo menor retangulo que possui a elipse dentro) no contexto do stamp
    xmin_s = x_ell.min() - x0
    xmax_s = x_ell.max() - x0
    ymin_s = y_ell.min() - y0
    ymax_s = y_ell.max() - y0
    if (mag<19):
        return xmin_s, ymin_s, xmax_s, ymax_s ## galáxias mais brilhantes, retorna o menor retangulo
    
    # galáxias menos brilhantes, pegamos o menor quadradado que tem a elipse dentro
    diff_x = xmax_s - xmin_s
    diff_y = ymax_s - ymin_s
    tamanho = max(diff_x, diff_y)
    centro_x, centro_y = (xmin_s + xmax_s)/2, (ymin_s + ymax_s)/2
    xmin_final = centro_x - tamanho/2
    xmax_final = centro_x + tamanho/2
    ymin_final = centro_y - tamanho/2
    ymax_final = centro_y + tamanho/2

    return xmin_final, ymin_final, xmax_final, ymax_final
    
    
def build_bounding_boxes_stamp(cat,x0,x1,y0,y1):
    """
    Essa função gera todas bounding box de galaxias Rex, DEV presentes no stamp com cordenadas x0, x1, y0, y1.
    Args:
        cat: catalago referente ao campo
        x0, x1, y0, y1: cordenadas extremas referentes ao stamp
        bx, by: cordenadas centrais do objeto principal do stamp
    Returns:
        bounging_boxes: array de arrays, onde cada elemento representa uma bounging box em função do yolo( class_id, height, width, x_center, y_center)
    """
    bounding_boxes = []
    stamp_w = x1 - x0
    stamp_h = y1 - y0
    for j in range(len(cat)):
            
            x = int(cat['bx'][j]) # centro do objeto
            y = int(cat['by'][j])
            shape_r = cat['shape_r'][j]
            isObjetctInStamp = is_in_stamp(x0,x1,y0,y1,x,y) # verifica se o objeto está dentro do stamp  
            if  isObjetctInStamp:
                 
                shape_e1 = cat['shape_e1'][j]
                shape_e2 = cat['shape_e2'][j]
                flux_r =  cat['flux_r'][j]
                mag_r = 22.5 - 2.5 * np.log10(flux_r) if flux_r > 0 else 99.0
                flux_ivar_r = cat['flux_ivar_r'][j]
                snr = flux_r*np.sqrt(flux_ivar_r)
                type = cat['type'][j]
                xmin,ymin, xmax,ymax = gera_bounding_box(x,y,shape_r,shape_e1,shape_e2,x0,y0,mag_r) # cordenadas da bounding box

                # CLIPPING,Garante bounding box dentro do stamp
                xmin_c = max(0, xmin)
                ymin_c = max(0, ymin)
                xmax_c = min(xmax, stamp_w)
                ymax_c = min(ymax, stamp_h)
                
                class_id = define_class(type)
                y_center = (ymax_c+ymin_c)/2
                x_center = (xmax_c+xmin_c)/2
                width = xmax_c-xmin_c
                height = ymax_c-ymin_c
                    
                if width < 10 or height < 10: # não aceita bounding boxes com menos de 8 pixeis( evitando objetos muitop pequenos, pois podem se confundir com background)
                    print("Não aceito essa bounding box")
                    continue
                #bounding_boxes.append([xmin,ymin,xmax,ymax,type]) #temporario para testes
                bounding_boxes.append([class_id,height,width,x_center,y_center]) ## atribui nossa bounding box
    if len(bounding_boxes)==0:
        print("Esse recorte não possui nenhum objeto presente")
    return bounding_boxes


def gera_obb_corners(bx, by, shape_r, shape_e1, shape_e2, x0, y0, mag, pixscale=0.262):
    """Calcula os 4 cantos (x1, y1, x2, y2, x3, y3, x4, y4) de galáxias REX/DEV no stamp."""
    bx_s = bx - x0
    by_s = by - y0

    # Coeficiente de elipticidade e ângulo de rotação theta
    e = np.sqrt(shape_e1**2 + shape_e2**2)
    theta = 0.5 * np.arctan2(shape_e2, shape_e1)

    # Definição dos semieixos a e b baseados na sua escala original
    base_scale = (shape_r / pixscale) if shape_r > 0 else 10.0
    scale_factor = 2.0 if mag < 14.0 else (1.4 if mag < 16.0 else 1.0)
    
    a = (1 + e) * 10
    b = (1 - e) * 10

    # Cantos centrados na origem sem rotação (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
    unrot_corners = [(-a, -b), (a, -b), (a, b), (-a, b)]

    # Aplicação da matriz de rotação e translação para o stamp
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rotated_corners = []
    
    for cx, cy in unrot_corners:
        x_rot = cx * cos_t - cy * sin_t + bx_s
        y_rot = cx * sin_t + cy * cos_t + by_s
        rotated_corners.append((x_rot, y_rot))

    return rotated_corners

def build_obb_boxes_stamp(cat, x0, x1, y0, y1):
    """Gera as caixas OBB para todas as galáxias REX e DEV presentes no stamp."""
    bounding_boxes = []
    
    for j in range(len(cat)):
        x = float(cat['bx'][j])
        y = float(cat['by'][j])
        
        if is_in_stamp(x0, x1, y0, y1, x, y):
            shape_r = cat['shape_r'][j]
            shape_e1 = cat['shape_e1'][j]
            shape_e2 = cat['shape_e2'][j]
            flux_r = cat['flux_r'][j]
            mag_r = 22.5 - 2.5 * np.log10(flux_r) if flux_r > 0 else 99.0
            obj_type = cat['type_clean'][j]

            corners = gera_obb_corners(x, y, shape_r, shape_e1, shape_e2, x0, y0, mag_r)
            class_id = define_class(obj_type)

            bounding_boxes.append([class_id, corners])
            
    return bounding_boxes


# ## Gerando os recortes de treino e validação a partir de todas imagens relacionadas às imagens dos campos presentes no diretório /data/raw/images/dr10/south

# In[9]:


warnings.simplefilter("ignore", UnitsWarning)
qtd_img_train = qtd_img_val = qtd_psf_train = qtd_non_psf_train = qtd_psf_val = qtd_non_psf_val =  0
base_path = Path("./data/raw/images/dr10/south/")

validation = [
    "0042m432",
    "0042m472",
    "0042m605",
    "0043m042",
    "0043m050",
    "0043m067",
    "0043m342",
    "0043m387",
    "0043m392",
    "0043m445",
    "0043m487",
    "0043m490",
    "0043m567",
    "0043m570",
    "0043m575",
    "0050m140",
    "0050m142",
]

for prefix_dir in base_path.iterdir():
    if prefix_dir.is_dir():
        prefix = prefix_dir.name

        for brick_dir in prefix_dir.iterdir():
            if brick_dir.is_dir():
                brick_name = brick_dir.name
                print("Gerando recortes para o campo: " + str(brick_name))

                # 1. Carrega a imagem multispectral completa (3600x3600x4)
                img = img_generator_multispectral(brick_name, prefix)

                for file in brick_dir.glob("*"):
                    if "tractor" in file.name:
                        # 2. Guarda o catálogo COMPLETO original
                        full_cat = Table.read(
                            f"./data/raw/images/dr10/south/{prefix}/{brick_name}/{file.name}"
                        )

                        ## padronizando o formato dos tipos
                        full_cat["type_clean"] = [
                                t.decode("utf-8").strip() if isinstance(t, bytes) else str(t).strip()
                                for t in full_cat["type"]
                            ]
                        # 3. MASCARAMENTO: Aplica a máscara de mediana sobre os objetos indesejados
                        # Recomenda-se aplicar especialmente na validação (ou em todo o dataset)
                        img = mask_non_target_objects(
                            img,
                            full_cat,
                            target_types=["REX", "DEV"],
                            scale_factor=3.5,
                        )

                        # 4. Agora sim, filtra o catálogo para criar as labels dos alvos (REX e DEV)
                        mask = np.isin(full_cat["type_clean"], ["REX", "DEV"])
                        cat = full_cat[mask]

                        mask2 = (
                            cat["flux_r"] * np.sqrt(cat["flux_ivar_r"])
                        ) > 10
                        cat = cat[mask2]

                        bit_sub_blob = 2**16
                        mask3 = (cat["maskbits"] & bit_sub_blob) == 0
                        cat = cat[mask3]

                        balanced_cat = balance_classes_cat(cat)

                # 5. Gera os stamps já recortando da imagem mascarada
                if brick_name not in validation:
                    qtd_imgs = gera_stamps(
                        img,
                        640,
                        128,
                        balanced_cat,
                        brick_name,
                        "train",
                        "tiff",
                    )
                    qtd_rex_train += np.sum(balanced_cat["type_clean"] == "REX")
                    qtd_dev_train += np.sum(balanced_cat["type_clean"] == "DEV")
                    qtd_img_train += qtd_imgs
                else:
                    qtd_imgs = gera_stamps(
                        img, 640, 128, cat, brick_name, "validation", "tiff"
                    )
                    qtd_rex_val += np.sum(cat["type_clean"] == "REX")
                    qtd_dev_val += np.sum(cat["type_clean"] == "DEV")
                    qtd_img_val += qtd_imgs

                print(f"Recortes de {brick_name} gerados com sucesso.\n")

print("Quantidade de imagens geradas para treinamento: " + str(qtd_img_train))
print("Quantidade total de REX para treinamento: " + str(qtd_rex_train))
print("Quantidade total de DEV para treinamento: " + str(qtd_dev_train))
print("---------------------------------------------------------")
print("Quantidade de imagens geradas para validação"+ str(qtd_img_val))
print("Quantidade total de REX para validação: " + str(qtd_rex_val))
print("Quantidade total de DEV para validação: " + str(qtd_dev_val))


# In[10]:


# from astropy.table import Table
# import numpy as np

# # Caminho do catálogo informado
# fits_path = "./data/raw/images/dr10/south/000/0003p012/tractor-0003p012.fits"

# # 1. Carrega o arquivo FITS
# cat = Table.read(fits_path)

# # 2. Padroniza a coluna 'type' tratando a conversão de bytes e removendo espaços
# types_clean = np.array([
#     t.decode("utf-8").strip() if isinstance(t, bytes) else str(t).strip()
#     for t in cat["type"]
# ])

# # 3. Contagem de PSF vs Não-PSF
# qtd_psf = np.sum(types_clean == "PSF")
# qtd_non_psf = np.sum(types_clean != "PSF")

# print(f"Total de objetos: {len(cat)}")
# print(f"Fontes PSF (Estrelas): {qtd_psf}")
# print(f"Fontes Não-PSF (Galáxias): {qtd_non_psf}\n")

# # 4. Detalhamento de todas as classes presentes no arquivo
# tipos, contagens = np.unique(types_clean, return_counts=True)
# print("--- Detalhamento por Tipo ---")
# for tipo, qtd in zip(tipos, contagens):
#     print(f"Classe {tipo:<5}: {qtd} objetos")

