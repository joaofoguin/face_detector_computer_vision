import cv2
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
 
# 1. Carregar a imagem
imagem = cv2.imread("img1.png")
 
# 2. Converter para escala de cinza — o detector trabalha em cinza
cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
 
# 3. Carregar o classificador pré-treinado de rostos (já vem com o OpenCV)
classificador = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
 
# 4. Detectar rostos na imagem em escala de cinza
rostos = classificador.detectMultiScale(cinza, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
 
print(f"Encontrei {len(rostos)} rosto(s)!")
 
# 5. Desenhar um retângulo verde ao redor de cada rosto encontrado
for (x, y, largura, altura) in rostos:
    cv2.rectangle(imagem, (x, y), (x + largura, y + altura), (0, 255, 0), 3)
 
# 6. Mostrar o resultado (convertendo de BGR para RGB antes de exibir)
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
plt.imshow(imagem_rgb)
plt.axis("off")
plt.show()