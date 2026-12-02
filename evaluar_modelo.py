
from pathlib import Path
import torch
import csv

from torch.utils.data import DataLoader

from crear_pares import separar_datos
from dataset import SignatureDataset
from arqui import SiameseNetwork


def main():

    # --------------------------------------------------
    # 1. Configuración inicial
    # --------------------------------------------------

    CARPETA_PROYECTO = Path(__file__).resolve().parent

    CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados"

    RUTA_MODELO = CARPETA_RESULTADOS / "mejor_modelo.pth"

    RUTA_CSV = CARPETA_RESULTADOS / "clasificacion_validacion.csv"

    # Seleccionar dispositivo
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", device)


    # --------------------------------------------------
    # 2. Cargar el mejor modelo
    # --------------------------------------------------

    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {RUTA_MODELO}"
        )

    # Cargar el checkpoint
    try:
        checkpoint = torch.load(
            RUTA_MODELO,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        # Compatibilidad con versiones anteriores de PyTorch
        checkpoint = torch.load(
            RUTA_MODELO,
            map_location=device
        )

    # Recuperar información del entrenamiento
    desviacion = float(checkpoint["desviacion_estandar"])

    umbral = float(checkpoint.get("umbral", 0.5))

    print("Mejor época:", checkpoint["epoca"])
    print("Pérdida de validación:", checkpoint["loss_val"])
    print("Desviación estándar:", desviacion)
    print("Umbral:", umbral)


    # --------------------------------------------------
    # 3. Reconstruir el conjunto de validación
    # --------------------------------------------------

    print("\nGenerando pares de validación...")

    parejas_train, parejas_val = separar_datos()

    print("Pares de validación:", len(parejas_val))

    # Utilizar la desviación estándar almacenada
    # en el checkpoint, sin recalcularla.

    val_dataset = SignatureDataset(
        parejas_val,
        desviacion
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )


    # --------------------------------------------------
    # 4. Reconstruir la arquitectura y cargar pesos
    # --------------------------------------------------

    print("\nCargando arquitectura...")

    model = SiameseNetwork().to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()


    # --------------------------------------------------
    # 5. Clasificar los pares de validación
    # --------------------------------------------------

    VP = 0
    FP = 0
    VN = 0
    FN = 0

    resultados = []

    indice_par = 0

    print("\nClasificando pares...")

    with torch.no_grad():

        for img1, img2, etiquetas in val_loader:

            # Trasladar imágenes al dispositivo
            img1 = img1.to(device)
            img2 = img2.to(device)

            # Obtener distancias
            distancias = model(img1, img2).view(-1)

            # Obtener predicciones
            predicciones = (distancias >= umbral).long()

            # Llevar resultados a CPU
            distancias = distancias.cpu()
            predicciones = predicciones.cpu()

            etiquetas = etiquetas.long()

            # Analizar cada par individualmente
            for i in range(len(etiquetas)):

                real = int(etiquetas[i].item())
                predicha = int(predicciones[i].item())

                distancia = float(distancias[i].item())

                ruta_1, ruta_2, _ = parejas_val[indice_par]

                # Determinar clasificación
                if real == 1 and predicha == 1:
                    clasificacion = "VP"
                    VP += 1

                elif real == 0 and predicha == 1:
                    clasificacion = "FP"
                    FP += 1

                elif real == 0 and predicha == 0:
                    clasificacion = "VN"
                    VN += 1

                else:
                    clasificacion = "FN"
                    FN += 1

                # Guardar información del par
                resultados.append({
                    "imagen_1": str(ruta_1),
                    "imagen_2": str(ruta_2),
                    "etiqueta_real": real,
                    "prediccion": predicha,
                    "distancia": distancia,
                    "clasificacion": clasificacion
                })

                indice_par += 1


    # --------------------------------------------------
    # 6. Calcular métricas
    # --------------------------------------------------

    total = VP + FP + VN + FN

    if total == 0:
        raise ValueError("No hay pares para evaluar.")

    accuracy = (VP + VN) / total

    precision = (
        VP / (VP + FP)
        if VP + FP > 0 else 0
    )

    recall = (
        VP / (VP + FN)
        if VP + FN > 0 else 0
    )

    specificity = (
        VN / (VN + FP)
        if VN + FP > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )


    # --------------------------------------------------
    # 7. Mostrar matriz de confusión
    # --------------------------------------------------

    print("\nMATRIZ DE CONFUSIÓN")

    print("\tPredicho 0\tPredicho 1")

    print(f"Real 0\t{VN}\t\t{FP}")

    print(f"Real 1\t{FN}\t\t{VP}")

    print("\nCLASIFICACIONES")

    print("Verdaderos positivos:", VP)
    print("Falsos positivos:", FP)
    print("Verdaderos negativos:", VN)
    print("Falsos negativos:", FN)

    print("\nMÉTRICAS")

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("Specificity:", specificity)
    print("F1-score:", f1)


    # --------------------------------------------------
    # 8. Guardar clasificación individual
    # --------------------------------------------------

    campos = [
        "imagen_1",
        "imagen_2",
        "etiqueta_real",
        "prediccion",
        "distancia",
        "clasificacion"
    ]

    with open(
        RUTA_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=campos
        )

        escritor.writeheader()
        escritor.writerows(resultados)

    print("\nClasificación guardada en:", RUTA_CSV)

    print("Evaluación finalizada.")


if __name__ == "__main__":
    main()
