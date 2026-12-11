# Detector de Rostos e Olhos — Visão Computacional

Trabalho da disciplina de **Visão Computacional**: detecção de rostos e olhos em imagens com **OpenCV**, usando os classificadores Haar Cascade que já vêm com a biblioteca.

## Scripts

| Arquivo | O que faz |
|---|---|
| `detector.py` | Detecta rostos e desenha um retângulo verde em volta de cada um |
| `detector2.py` | Detecta rostos e, dentro de cada rosto, procura os olhos; escreve a contagem na imagem |

## Como funciona

1. Carrega a imagem e converte para escala de cinza.
2. Aplica o classificador `haarcascade_frontalface_default.xml` para achar os rostos.
3. No `detector2.py`, procura olhos (`haarcascade_eye.xml`) só dentro da região de cada rosto, o que reduz falsos positivos.
4. Desenha os retângulos e mostra o resultado com Matplotlib.

## Como rodar

```bash
pip install opencv-python matplotlib
python detector2.py
```

Os scripts leem a imagem pelo nome definido no código (`img1.png` no `detector.py` e `img1.jpg` no `detector2.py`). Coloque a imagem na mesma pasta com esse nome, ou ajuste o nome no código.

## Tecnologias

Python · OpenCV · Matplotlib
