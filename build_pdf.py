# -*- coding: utf-8 -*-
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
)
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER

OUT = r"Laboratorio_3_RNN_LSTM_Reporte.pdf"
FIGDIR = "figures/"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Small", fontSize=8.3, leading=10.2, spaceAfter=4, alignment=TA_JUSTIFY))
styles.add(ParagraphStyle(name="SmallBold", parent=styles["Small"], fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H1", fontSize=13, leading=15, spaceBefore=6, spaceAfter=4, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H2", fontSize=10.5, leading=12, spaceBefore=6, spaceAfter=3, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="Title2", fontSize=15, leading=18, alignment=TA_CENTER, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="Sub", fontSize=9.5, leading=12, alignment=TA_CENTER))
styles.add(ParagraphStyle(name="TableCell", fontSize=6.6, leading=7.8))
styles.add(ParagraphStyle(name="TableHead", fontSize=6.8, leading=8, fontName="Helvetica-Bold", textColor=colors.white))

doc = SimpleDocTemplate(
    OUT, pagesize=letter,
    leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.3 * cm, bottomMargin=1.3 * cm,
)

story = []

def P(text, style="Small"):
    story.append(Paragraph(text, styles[style]))

def sp(h=4):
    story.append(Spacer(1, h))

# ---------------------------------------------------------------- Header
P("Laboratorio #3 — Redes Neuronales Recurrentes y LSTM", "Title2")
P("CC3092 - Deep Learning y Sistemas Inteligentes", "Sub")
P("Angel Esteban Esquit (AngelEsquit) &middot; angelestebanesquit@gmail.com &middot; 21 de agosto de 2026", "Sub")
sp(6)

P("Se entrenaron y compararon tres arquitecturas de clasificación de sentimiento (IMDB Reviews, "
  "50,000 reseñas balanceadas): un MLP sobre embeddings promediados, una RNN simple (<b>nn.RNN</b>) "
  "y una LSTM (<b>nn.LSTM</b>), ambas many-to-one, con 15 iteraciones de hiperparámetros (5 por "
  "arquitectura) más 4 iteraciones adicionales del experimento de longitud de secuencia (19 en "
  "total). Todo el pipeline, resultados y gráficas de este reporte provienen de una ejecución real "
  "y completa del notebook <font face='Courier'>Lab3_RNN_LSTM.ipynb</font> (GPU NVIDIA GTX 1660 Super).", "Small")

# ---------------------------------------------------------------- Section 1: layers
P("1. Investigación: capas de PyTorch para RNN y LSTM", "H1")

layer_items = [
    ("nn.Embedding", "Tabla de lookup entrenable que mapea índices de tokens a vectores densos. "
     "Parámetros clave: <i>num_embeddings</i> (tamaño de vocabulario), <i>embedding_dim</i>, "
     "<i>padding_idx</i> (fija en 0 el vector del token &lt;pad&gt;, sin gradiente)."),
    ("nn.RNN", "RNN de Elman: h_t = tanh(W_ih x_t + W_hh h_{t-1} + b). Parámetros: <i>input_size</i>, "
     "<i>hidden_size</i>, <i>num_layers</i> (apilado), <i>batch_first</i>, <i>dropout</i> "
     "(entre capas apiladas, solo si num_layers&gt;1). Retorna la secuencia de salidas y h_n."),
    ("nn.LSTM", "Variante con memoria de largo plazo vía compuertas; mismos parámetros que nn.RNN, "
     "pero retorna también el estado de celda c_n. Diseñada para mitigar vanishing gradient."),
    ("pad_sequence / pack_padded_sequence / pad_packed_sequence",
     "<i>pad_sequence</i> agrupa tensores de longitud variable en un tensor paddeado. "
     "<i>pack_padded_sequence</i> (con las longitudes reales) le indica a la RNN/LSTM cuántos pasos "
     "reales procesar por secuencia, evitando aprender del padding. <i>pad_packed_sequence</i> "
     "revierte la salida empaquetada a un tensor denso (útil si se necesita toda la secuencia de "
     "salidas, p. ej. para attention)."),
    ("clip_grad_norm_", "Recorta la norma global de los gradientes a <i>max_norm</i> tras "
     "<i>backward()</i> y antes de <i>step()</i>; técnica estándar contra exploding gradient."),
    ("nn.Dropout en capas recurrentes", "Aplicado vía el argumento <i>dropout</i> de nn.RNN/nn.LSTM, "
     "apaga unidades entre capas apiladas (no dentro de la recurrencia temporal); también se aplicó "
     "explícitamente sobre el último hidden state antes de la capa de clasificación."),
]
for name, desc in layer_items:
    P(f"<b>{name}:</b> {desc}", "Small")

P("<b>Hidden vs. cell state:</b> h_t es la salida expuesta/realimentada de la celda en cada paso; "
  "c_t es una memoria interna actualizada mayormente con operaciones lineales/moduladas por "
  "compuertas, que retiene información por más pasos sin atenuarse tan rápido (h_t = o_t·tanh(c_t)).", "Small")
P("<b>Vanishing/exploding gradient:</b> en BPTT el gradiente hacia un paso temprano se multiplica "
  "repetidamente por la matriz recurrente y la derivada de la no linealidad, una vez por paso de "
  "tiempo; si esos factores son &lt;1 el gradiente decae exponencialmente (vanishing), si son &gt;1 "
  "explota. Cuantos más pasos (secuencias más largas), más severo el efecto.", "Small")
P("<b>Cómo mitigan las compuertas de la LSTM:</b> la actualización c_t = f_t·c_{t-1} + i_t·c_cand es "
  "aditiva (no una multiplicación repetida por la misma matriz), creando un \"atajo\" por el que el "
  "gradiente fluye casi sin atenuarse cuando f_t≈1, permitiendo aprender dependencias más largas que "
  "una RNN simple.", "Small")

# ---------------------------------------------------------------- Section 2: dataset/methodology
P("2. Dataset y metodología (resumen)", "H1")
P("IMDB (HuggingFace <font face='Courier'>stanfordnlp/imdb</font>, alias vigente de <font face='Courier'>imdb</font>, "
  "roto en versiones recientes de <font face='Courier'>datasets</font>): 25,000 train / 25,000 test, "
  "balanceado 50/50. Tokenización por palabra (regex + minúsculas, tras limpiar tags "
  "<font face='Courier'>&lt;br /&gt;</font>). Longitud: min=10, max=2462, media=232, mediana=173 "
  "tokens (p90=455, p95=596). Vocabulario de 20,000 palabras (cobertura 97.3% de tokens en train), "
  "resto mapeado a &lt;unk&gt;. Split adicional train/val 80/20 estratificado (20,000/5,000), test "
  "oficial reservado para evaluación única. MAX_LEN=256 para los experimentos principales.", "Small")

# ---------------------------------------------------------------- Section 3: results table
P("3. Tabla de resultados de las iteraciones", "H1")

header = ["Arq.", "Iteración", "hidden/emb", "dropout", "lr", "wd", "clip", "#params", "t(s)", "val_acc", "val_F1"]

rows_data = [
    ("MLP", "MLP-1 (baseline)", "emb100/h128", "0.0", "1e-3", "0", "-", "2,013,386", "3.7", "0.8642", "0.8642"),
    ("MLP", "MLP-2 (deep+drop)", "emb100/h256,128", "0.3", "1e-3", "0", "-", "2,059,210", "3.8", "0.8636", "0.8634"),
    ("MLP", "MLP-3 (emb+wd) *", "emb200/h128", "0.5", "1e-3", "1e-5", "-", "4,026,386", "4.6", "0.8666", "0.8666"),
    ("MLP", "MLP-4 (lr bajo)", "emb100/h128", "0.3", "1e-4", "0", "-", "2,013,386", "3.6", "0.7338", "0.7336"),
    ("MLP", "MLP-5 (chico+wd)", "emb100/h64", "0.2", "1e-3", "1e-4", "-", "2,006,794", "3.6", "0.8410", "0.8410"),
    ("RNN", "RNN-1 (baseline)", "h64/1capa", "0.0", "1e-3", "0", "no", "2,010,954", "13.9", "0.7118", "0.7116"),
    ("RNN", "RNN-2 (drop+clip) *", "h128/1capa", "0.3", "1e-3", "0", "5.0", "2,029,898", "14.4", "0.7266", "0.7266"),
    ("RNN", "RNN-3 (2 capas)", "h128/2capas", "0.3", "1e-3", "0", "5.0", "2,062,922", "30.2", "0.6052", "0.6052"),
    ("RNN", "RNN-4 (+wd)", "h128/1capa", "0.3", "1e-3", "1e-5", "5.0", "2,029,898", "15.5", "0.6954", "0.6951"),
    ("RNN", "RNN-5 (grande, lr bajo)", "h256/1capa", "0.5", "5e-4", "0", "5.0", "2,092,362", "20.2", "0.6440", "0.6417"),
    ("LSTM", "LSTM-1 (baseline)", "h64/1capa", "0.0", "1e-3", "0", "no", "2,042,826", "16.9", "0.8052", "0.8050"),
    ("LSTM", "LSTM-2 (drop+clip)", "h128/1capa", "0.3", "1e-3", "0", "5.0", "2,118,218", "23.4", "0.7868", "0.7842"),
    ("LSTM", "LSTM-3 (2 capas)", "h128/2capas", "0.3", "1e-3", "0", "5.0", "2,250,314", "48.7", "0.7094", "0.7094"),
    ("LSTM", "LSTM-4 (+wd) *", "h128/1capa", "0.3", "1e-3", "1e-5", "5.0", "2,118,218", "23.3", "0.8246", "0.8246"),
    ("LSTM", "LSTM-5 (grande, lr bajo)", "h256/1capa", "0.5", "5e-4", "0", "5.0", "2,367,306", "38.4", "0.8090", "0.8081"),
]

table_rows = [[Paragraph(h, styles["TableHead"]) for h in header]]
for r in rows_data:
    table_rows.append([Paragraph(str(c), styles["TableCell"]) for c in r])

col_widths = [1.0*cm, 2.7*cm, 2.1*cm, 1.15*cm, 1.0*cm, 0.9*cm, 0.85*cm, 1.85*cm, 0.95*cm, 1.15*cm, 1.15*cm]
t = Table(table_rows, colWidths=col_widths, repeatRows=1)
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3864")),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
]))
story.append(t)
sp(3)
P("Métricas calculadas sobre validación, en el mejor checkpoint por época (menor val_loss) de cada "
  "iteración de 5 épocas. (*) = mejor configuración de cada arquitectura, seleccionada por F1 macro "
  "de validación y evaluada una única vez sobre test (sección 4). wd = weight decay, clip = "
  "gradient-clipping (max-norm).", "Small")

story.append(Spacer(1, 4))
story.append(Table([[""]], colWidths=[17*cm], rowHeights=[0.1]))  # page-break helper not needed; content flows

# ---------------------------------------------------------------- Section 4: comparison
P("4. Comparación de arquitecturas (mejor configuración, evaluada en test)", "H1")

comp_header = ["Arquitectura", "#parámetros", "t entren. (s)", "Test acc.", "Test prec.", "Test recall", "Test F1", "F1/1k params"]
comp_rows = [
    ("MLP", "4,026,386", "4.6", "0.8624", "0.8624", "0.8624", "0.8624", "0.000214"),
    ("RNN", "2,029,898", "14.4", "0.7244", "0.7248", "0.7244", "0.7243", "0.000357"),
    ("LSTM", "2,118,218", "23.3", "0.8084", "0.8085", "0.8084", "0.8084", "0.000382"),
]
ct_rows = [[Paragraph(h, styles["TableHead"]) for h in comp_header]]
for r in comp_rows:
    ct_rows.append([Paragraph(str(c), styles["TableCell"]) for c in r])
ct = Table(ct_rows, colWidths=[2.1*cm, 2.2*cm, 2.0*cm, 1.9*cm, 1.9*cm, 2.0*cm, 1.7*cm, 2.1*cm])
ct.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3864")),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
]))
story.append(ct)
sp(3)

P("MLP &gt; LSTM &gt; RNN en test (0.8624 / 0.8084 / 0.7243 F1). El MLP tiene más parámetros (su "
  "mejor configuración usa embeddings de 200-d) pero entrena 3-5x más rápido al no tener recurrencia "
  "(totalmente paralelizable). Por F1 obtenido por cada 1,000 parámetros, la LSTM es la más "
  "eficiente, seguida de la RNN, y de último el MLP. <b>Experimento de longitud de secuencia:</b> "
  "con MAX_LEN=50, val_F1 RNN=0.6223 y LSTM=0.7583; con MAX_LEN=500, RNN=0.7232 (+0.10) y "
  "LSTM=0.8190 (+0.06). Ambas mejoran con más contexto, pero la LSTM domina en <i>todas</i> las "
  "longitudes — incluso truncada a 50 tokens supera a la RNN con 500.", "Small")

img_w = 8.15 * cm
story.append(Table([
    [Image(FIGDIR + "fig_comparison.png", width=17*cm, height=17*cm*0.34)],
], colWidths=[17*cm]))
sp(2)
story.append(Table([
    [Image(FIGDIR + "fig_seqlen_effect.png", width=8.3*cm, height=8.3*cm*0.72),
     Image(FIGDIR + "fig_confusion_matrices.png", width=8.3*cm, height=8.3*cm*0.34)],
], colWidths=[8.5*cm, 8.5*cm]))

# ---------------------------------------------------------------- Section 5: discussion
P("5. Análisis de resultados y conclusiones", "H1")

P("<b>Hiperparámetros con mayor impacto:</b> en el MLP, bajar lr a 1e-4 fue lo más perjudicial "
  "(val_F1=0.7336 vs. ~0.86 del resto); el mayor aporte positivo fue capacidad+regularización leve "
  "(MLP-3). En RNN y LSTM, apilar una <b>segunda capa</b> fue lo más dañino en ambas: el "
  "entrenamiento se volvió inestable (colapso a F1=0.33 en la época 3 en ambos casos) y terminó "
  "siendo la peor iteración de su arquitectura. El mayor impacto positivo en la RNN fue "
  "<i>dropout + gradient clipping</i> (RNN-2); en la LSTM, <i>weight decay</i> (LSTM-4).", "Small")

P("<b>Regularización:</b> ayudó de forma distinta por arquitectura — marginal en el MLP (la tarea "
  "ya es fácil para bag-of-embeddings), dropout+clipping fue lo mejor para la RNN (agregar wd no "
  "sumó más), y weight decay fue lo más efectivo para la LSTM (mayor capacidad real, más riesgo de "
  "overfitting). En ambas recurrentes, profundidad extra sin más épocas fue contraproducente.", "Small")

P("<b>MLP vs. RNN vs. LSTM:</b> el MLP ganó en test pese a ignorar el orden de las palabras, "
  "consistente con que gran parte de la señal de sentimiento en IMDB es léxica. Entre los modelos "
  "secuenciales, la LSTM superó claramente a la RNN (+8.4 F1), reflejando su mejor capacidad de "
  "propagar información relevante través de dependencias largas gracias a sus compuertas.", "Small")

P("<b>Longitud de secuencia y vanishing gradient:</b> la RNN mejora con más contexto pero nunca "
  "alcanza a la LSTM ni con 10x más tokens, consistente con que el vanishing gradient limita cuánto "
  "puede aprovechar ese contexto adicional; la LSTM sí lo aprovecha mejor gracias al camino aditivo "
  "de su estado de celda.", "Small")

P("<b>Errores más comunes:</b> revisando ejemplos mal clasificados por la LSTM en test (19.16% de "
  "error), predominan reseñas con <i>sentimiento mixto/matizado</i> (críticas puntuales dentro de un "
  "veredicto global positivo), <i>sarcasmo/ironía</i> (tono aparentemente elogioso usado para "
  "criticar) y reseñas cortas con <i>señales contradictorias</i> (elogios parciales + veredicto "
  "final negativo). No se concentran en reseñas extremadamente largas, sino en casos que requieren "
  "razonamiento composicional más allá de palabras individuales.", "Small")

P("<b>Recomendación de producción:</b> priorizando exactitud y eficiencia conjuntamente, el <b>MLP "
  "sobre embeddings promediados</b> es la elección más pragmática con estos resultados: mejor F1 y "
  "3-5x más rápido de entrenar/inferir al ser totalmente paralelizable. La LSTM sería preferible si "
  "el problema exigiera modelar explícitamente orden/dependencias largas más complejas que en "
  "reseñas de películas. La RNN simple no se justifica frente a la LSTM en ningún escenario de este "
  "laboratorio (costo similar, desempeño consistentemente peor). A mayor escala, la comparación "
  "relevante hoy sería frente a Transformers pre-entrenados (self-attention paralelizable + mejor "
  "modelado de contexto largo), previsiblemente superiores a las tres arquitecturas aquí evaluadas.", "Small")

sp(6)
P("<b>Repositorio (Git):</b> https://github.com/AngelEsquit/Lab3-DL — contiene el notebook completo "
  "y comentado (<font face='Courier'>Lab3_RNN_LSTM.ipynb</font>), este reporte y las figuras "
  "generadas.", "SmallBold")

doc.build(story)
print("PDF generado:", OUT)
