import cv2
import matplotlib.pyplot as plt

# 1. Carregar a imagem
imagem = cv2.imread("img1.jpg")

# 2. Converter para escala de cinza
cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)

# 3. Carregar os classificadores pré-treinados
classificador_rosto = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
classificador_olho = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# 4. Detectar rostos
rostos = classificador_rosto.detectMultiScale(cinza, scaleFactor=1.05, minNeighbors=5, minSize=(30, 30))
print(f"Encontrei {len(rostos)} rosto(s)!")

total_olhos = 0

# 5. Para cada rosto: desenhar retângulo e procurar olhos só dentro dele
for (x, y, largura, altura) in rostos:
    cv2.rectangle(imagem, (x, y), (x + largura, y + altura), (0, 255, 0), 3)

    regiao_cinza = cinza[y:y+altura, x:x+largura]
    regiao_colorida = imagem[y:y+altura, x:x+largura]

    tamanho_minimo = (int(largura * 0.15), int(altura * 0.15))
    olhos = classificador_olho.detectMultiScale(regiao_cinza, scaleFactor=1.1, minNeighbors=4, minSize=tamanho_minimo)

    total_olhos += len(olhos)
    for (ox, oy, olargura, oaltura) in olhos:
        cv2.rectangle(regiao_colorida, (ox, oy), (ox + olargura, oy + oaltura), (255, 0, 0), 2)

print(f"Encontrei {total_olhos} olho(s) no total.")

# 6. Escrever a contagem na imagem
texto = f"Rostos: {len(rostos)} | Olhos: {total_olhos}"
cv2.putText(imagem, texto, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

# 7. Exibir (uma única vez)
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
plt.imshow(imagem_rgb)
plt.axis("off")
plt.show()

# 8. Salvar
cv2.imwrite("resultado_deteccao.jpg", imagem)
print("Imagem salva como resultado_deteccao.jpg")