# Normalizador ortográfico de otomí con LoRA

## Proyecto Final - Aproximaciones contemporáneas en la lingüística computacional

- Diego Alberto Barriga Martínez
- 10 de Diciembre 2026

## 1. Pregunta y objetivo

¿Puede un modelo de lenguaje pequeño, ajustado con pares de normalización
generados automáticamente, mejorar la conversión entre las ortografías OTS,
OTQ e INALI del otomí frente a los sistemas publicados?

El objetivo fue construir y evaluar un normalizador de otomí que convierta
textos entre esas convenciones y que pueda ejecutarse como prototipo
interactivo.

## 2. Justificación y relevancia

La coexistencia de convenciones ortográficas dificulta comparar y reutilizar
textos en otomí. Un normalizador puede facilitar ese intercambio y reducir
tareas repetitivas de conversión. Como las formas paralelas anotadas son
limitadas, este proyecto explora si un transductor finito (FST) puede generar
pares de entrenamiento útiles para adaptar un modelo pequeño con un costo
menor que entrenarlo desde cero.

## 3. Metodología

Se generaron pares de texto mediante el FST de `elotl` y se ajustó un único
adaptador LoRA de Qwen3.5-0.8B para cinco direcciones: OTS→INALI,
OTS+OTQ→INALI, OTS→OTQ, INALI→OTS y OTQ→OTS. El modelo se entrenó con tres
semillas; la evaluación principal usa el formato completion, el mismo formato
que el entrenamiento.

En **completion**, el prompt se envía como texto plano y termina con el espacio
de respuesta que el modelo debe completar; este es el formato usado durante el
entrenamiento. En **chat**, el mismo prompt se envuelve como un mensaje de
usuario en la plantilla del tokenizer. Se incluye para comparar con el
baseline sin entrenar, que también usa chat. Cambia el formato de entrada, no
la tarea de normalización.

**Flujo:** corpus otomí → pares de ortografía generados por FST → ajuste LoRA
→ predicciones en cinco direcciones → comparación con referencias publicadas.

Se usaron los prompts publicados, temperatura 0.2 y 191 ejemplos de prueba.
Las predicciones crudas se conservaron y se puntuó su versión parseada: el
protocolo toma la primera línea no vacía, retira la etiqueta de destino y
descarta ecos del marcador de respuesta. En las salidas entrenadas no hubo
ecos del marcador ni fugas de razonamiento. La auditoría registró estos
formatos en 2,865 salidas por modo:

| Modo | Una línea | Varias líneas | Etiqueta de otra norma |
|---|---:|---:|---:|
| Completion | 32 | 2,833 | 0 |
| Chat | 2,685 | 127 | 53 |

Las respuestas multilínea no se descartan automáticamente: se conserva su
primera línea. Las etiquetas de otra norma se mantienen en la predicción y
cuentan en la evaluación.

## 4. Corpus y datos

El corpus de entrenamiento fue `tsunkua`, distribuido con el paquete `elotl`:
4,923 textos etiquetados como otomí. Se usaron 4,645 textos para sintetizar
20,251 ejemplos de entrenamiento en las cinco direcciones. Se excluyeron los
duplicados y las coincidencias con los conjuntos de evaluación; también se
retiró un caso que coincidía con evaluación después de aplicar el FST. La
auditoría final encontró **cero coincidencias** en los prompts y objetivos del
set de entrenamiento.

La evaluación utiliza el conjunto publicado de `fstvsicl`: 191 oraciones de
prueba y 10 de apoyo. Estas oraciones no se usaron para entrenar. Los baselines
FST e ICL se tomaron del mismo estudio.

## 5. Herramientas y métricas

Se utilizaron el FST del paquete `elotl`, Qwen3.5-0.8B y LoRA mediante PEFT y
TRL. Las corridas se realizaron en una NVIDIA RTX 3090. Se midieron WER y CER
en porcentaje; **un valor menor indica menos errores**. Los resultados de
LoRA son el promedio y la desviación estándar entre tres semillas. Las
referencias comparadas son el FST publicado, el mejor sistema ICL publicado
por dirección y Qwen sin ajustar en modo few-shot. La corrida usó PyTorch
2.15.0+cu132, Transformers 5.27.0, PEFT 0.22.0 y TRL 1.19.0.

## Resultados y prototipo

El ajuste LoRA obtuvo menor WER que el FST, el mejor ICL y el modelo sin
ajustar en las cinco direcciones. La semilla 2 tuvo el menor WER promedio
entre direcciones (4.28%). Los baselines publicados se tomaron del trabajo
base [@gutierrez-vasques-etal-2025-fsts].

| Dirección | LoRA WER ± DE | LoRA CER | FST WER | Mejor ICL WER | Qwen sin ajustar, few-shot |
|---|---:|---:|---:|---:|---:|
| OTS→INALI | **4.64 ± 1.23** | 0.93 | 20.27 | 11.35 | 25.99 |
| OTS+OTQ→INALI | **3.55 ± 0.32** | 0.66 | 10.78 | 6.15 | 12.25 |
| OTS→OTQ | **5.36 ± 1.10** | 1.35 | 20.97 | 11.79 | 24.55 |
| INALI→OTS | **4.81 ± 0.05** | 1.16 | 6.08 | 14.30 | 28.76 |
| OTQ→OTS | **4.85 ± 0.05** | 1.17 | 6.08 | 14.39 | 27.40 |

Los valores de ICL corresponden a GPT-4o, excepto OTQ→OTS, cuyo mejor sistema
es Llama 3.1 70B. Las métricas se calcularon sobre el benchmark; no demuestran
por sí solas desempeño en todas las variantes del otomí. Además, el modelo
aprendió de etiquetas generadas por FST, no de nuevas transcripciones
humanas; la calidad de esas etiquetas limita lo que puede aprender.

**WER por dirección y baselines**

![WER por dirección para LoRA y los baselines.](proyecto/figuras/wer-by-direction.png)

**Comparación entre los modos completion y chat**

![WER de los modos de generación frente a los baselines.](proyecto/figuras/mode-gap.png)

El prototipo interactivo está en
[`proyecto/normalizador_otomi.ipynb`](proyecto/normalizador_otomi.ipynb). El
adaptador publicado puede consultarse en
[Hugging Face](https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b).

## Materiales del proyecto

- Datos y scripts del proyecto: [`data/index.md`](data/index.md) y [`proyecto/pipeline/`](proyecto/pipeline/).
- Resultados de las corridas: `proyecto/pipeline/out/scores.tsv`, `parse_modes.tsv` y `leak_audit.tsv`.
