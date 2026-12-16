import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State

artefacto = joblib.load("modelo_final.joblib")
modelo = artefacto["modelo"]
columnas_modelo = artefacto["columnas"]
umbral_default = float(artefacto["umbral_optimo"])
df_umbrales = artefacto["tabla_umbrales"]
df_factores = artefacto["factores_importancia"].reset_index().rename(columns={"index": "Variable"})
df_dash = pd.read_csv("datos_dashboard.csv")

fila_base = {}
for col in columnas_modelo:
    if col in df_dash.columns and pd.api.types.is_numeric_dtype(df_dash[col]):
        fila_base[col] = float(df_dash[col].median())
    elif col in df_dash.columns:
        fila_base[col] = str(df_dash[col].mode()[0])
    else:
        fila_base[col] = 0

opciones_empleo = [{"label": str(v), "value": str(v)} for v in sorted(df_dash["EMPLOYMENT_TYPE"].dropna().unique())]
opciones_estado = [{"label": f"Estado {v}", "value": v} for v in sorted(df_dash["STATE_ID"].dropna().unique())]
opciones_fab = [{"label": f"Fabricante {v}", "value": v} for v in sorted(df_dash["MANUFACTURER_ID"].dropna().unique())]

app = Dash(__name__, title="Analítica de Riesgo Vehicular")
server = app.server

fig_umbrales = go.Figure()
fig_umbrales.add_trace(go.Scatter(x=df_umbrales["Umbral_Corte"], y=df_umbrales["% Créditos Aprobados (Ventas)"], mode="lines+markers", name="% Aprobación (Ventas)", line=dict(color="#1f77b4", width=3)))
fig_umbrales.add_trace(go.Scatter(x=df_umbrales["Umbral_Corte"], y=df_umbrales["% Impagos Frenados / Recall (Riesgos)"], mode="lines+markers", name="% Impagos Frenados (Riesgos)", line=dict(color="#2ca02c", width=3)))
fig_umbrales.add_trace(go.Scatter(x=df_umbrales["Umbral_Corte"], y=df_umbrales["% Mora en Cartera Aprobada"], mode="lines+markers", name="% Mora Cartera Aprobada", line=dict(color="#d62728", width=3, dash="dash")))
fig_umbrales.add_vline(x=umbral_default, line_dash="dot", line_color="black", annotation_text=f"Óptimo ({umbral_default:.2f})")
fig_umbrales.update_layout(title="Trade-off del Umbral: Volumen (Ventas) vs. Mora (Riesgos)", xaxis_title="Umbral de impago", yaxis_title="Porcentaje (%)", template="plotly_white", hovermode="x unified")

top10_f = df_factores.head(10).sort_values("Importancia_ROC_AUC")
fig_factores = px.bar(top10_f, x="Importancia_ROC_AUC", y="Variable", color="Direccion_Riesgo", orientation="h", title="Top 10 Factores Asociados al Impago", color_discrete_map={"Aumenta riesgo (+)": "#d9534f", "Reduce riesgo (-)": "#2b5c8f", "Efecto mixto / categórica": "#7f7f7f"}, template="plotly_white")

df_dash["Rango_LTV"] = pd.cut(df_dash["LTV"], bins=[0, 60, 75, 85, 100], labels=["<=60%", "61-75%", "76-85%", ">85%"])
mora_ltv = df_dash.groupby(["Rango_LTV", "EMPLOYMENT_TYPE"], observed=False)["LOAN_DEFAULT"].mean().reset_index()
mora_ltv["Tasa_Mora_%"] = (mora_ltv["LOAN_DEFAULT"] * 100).round(2)
fig_mora_segmento = px.bar(mora_ltv, x="Rango_LTV", y="Tasa_Mora_%", color="EMPLOYMENT_TYPE", barmode="group", title="Tasa Histórica de Impago (%) por Rango de LTV y Tipo de Empleo", template="plotly_white")

card_style = {"flex": "1", "minWidth": "160px", "backgroundColor": "white", "padding": "18px", "borderRadius": "8px", "textAlign": "center", "boxShadow": "0 2px 4px rgba(0,0,0,0.06)"}
box_style = {"flex": "1", "minWidth": "320px", "backgroundColor": "white", "padding": "20px", "borderRadius": "8px", "boxShadow": "0 2px 4px rgba(0,0,0,0.08)"}
inp_style = {"width": "100%", "padding": "7px", "marginBottom": "12px", "boxSizing": "border-box"}

app.layout = html.Div(style={"fontFamily": "Arial, sans-serif", "backgroundColor": "#f4f6f9", "padding": "20px"}, children=[
    html.Div(style={"backgroundColor": "#1b365d", "color": "white", "padding": "20px", "borderRadius": "8px", "marginBottom": "16px"}, children=[
        html.H1("Prototipo Analítico: Evaluación de Crédito Vehicular", style={"margin": "0 0 6px 0", "fontSize": "26px"}),
        html.P(f"Gerencia de Riesgos y Gerencia de Ventas | Modelo: {artefacto['nombre_modelo']}", style={"margin": "0", "opacity": "0.9"})
    ]),
    html.Div(style={"backgroundColor": "#e8f1fa", "borderLeft": "5px solid #1b365d", "padding": "12px 16px", "borderRadius": "4px", "marginBottom": "20px"}, children=[
        html.Strong("Instrucciones: "),
        html.Span("1) Ingrese los datos del solicitante y presione 'Evaluar Solicitud'. 2) Ajuste el umbral (óptimo: 0.50) para simular políticas. 3) Revise 'Panorama de Cartera' para ver los impulsores de riesgo.")
    ]),
    dcc.Tabs([
        dcc.Tab(label="1. Simulador de Solicitud (Modelo Predictivo)", children=[
            html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "20px", "marginTop": "20px"}, children=[
                html.Div(style=box_style, children=[
                    html.H3("Parámetros del Solicitante y Vehículo", style={"color": "#1b365d", "marginTop": "0"}),
                    html.Label(html.Strong("Relación Préstamo / Valor Vehículo (LTV %):")),
                    dcc.Slider(id="in-ltv", min=20, max=100, step=1, value=75, marks={20: "20%", 50: "50%", 75: "75%", 95: "95%"}),
                    html.Br(),
                    html.Label("Puntaje Buró de Crédito (SCORE_BURO):"),
                    dcc.Input(id="in-score", type="number", value=650, min=0, max=900, style=inp_style),
                    html.Label("Monto Solicitado / Desembolso (DISBURSED_AMOUNT):"),
                    dcc.Input(id="in-monto", type="number", value=55000, min=5000, style=inp_style),
                    html.Label("Costo del Vehículo (ASSET_COST):"),
                    dcc.Input(id="in-costo", type="number", value=75000, min=10000, style=inp_style),
                    html.Label("Edad del Solicitante (años):"),
                    dcc.Input(id="in-edad", type="number", value=34, min=18, max=80, style=inp_style),
                    html.Label("Tipo de Empleo:"),
                    dcc.Dropdown(id="in-empleo", options=opciones_empleo, value=opciones_empleo[0]["value"], clearable=False, style={"marginBottom": "12px"}),
                    html.Label("Consultas recientes a Buró (NO_OF_INQUIRIES):"),
                    dcc.Input(id="in-consultas", type="number", value=0, min=0, max=30, style=inp_style),
                    html.Label("Cuentas en mora últimos 6 meses:"),
                    dcc.Input(id="in-mora6m", type="number", value=0, min=0, max=20, style=inp_style),
                    html.Label("Estado / Región (STATE_ID):"),
                    dcc.Dropdown(id="in-estado", options=opciones_estado, value=opciones_estado[0]["value"], clearable=False, style={"marginBottom": "12px"}),
                    html.Label("Fabricante del Vehículo (MANUFACTURER_ID):"),
                    dcc.Dropdown(id="in-fab", options=opciones_fab, value=opciones_fab[0]["value"], clearable=False, style={"marginBottom": "16px"}),
                    html.Hr(),
                    html.Label(html.Strong("Umbral de Decisión Gerencia de Riesgos (Óptimo = 0.50):")),
                    dcc.Slider(id="in-umbral", min=0.25, max=0.75, step=0.05, value=umbral_default, marks={0.25: "0.25", 0.50: "0.50 (Óptimo)", 0.75: "0.75"}),
                    html.Br(),
                    html.Button("Evaluar Solicitud", id="btn-evaluar", n_clicks=0, style={"width": "100%", "padding": "12px", "backgroundColor": "#1b365d", "color": "white", "border": "none", "borderRadius": "6px", "fontSize": "16px", "fontWeight": "bold", "cursor": "pointer"})
                ]),
                html.Div(style=box_style, children=[
                    html.H3("Resultado de Evaluación Crediticia", style={"color": "#1b365d", "marginTop": "0"}),
                    html.Div(id="banner-decision"),
                    dcc.Graph(id="grafico-gauge"),
                    html.Div(id="resumen-operacion", style={"backgroundColor": "#f8f9fa", "padding": "15px", "borderRadius": "6px", "border": "1px solid #e1e4e8"})
                ])
            ])
        ]),
        dcc.Tab(label="2. Panorama de Cartera y Umbral (Riesgos vs. Ventas)", children=[
            html.Div(style={"marginTop": "20px"}, children=[
                html.Div(style={"display": "flex", "gap": "15px", "flexWrap": "wrap", "marginBottom": "20px"}, children=[
                    html.Div(style=card_style, children=[html.H4("Mora Histórica Base", style={"margin": "0", "color": "#666", "fontSize": "14px"}), html.H2("21.71%", style={"margin": "8px 0 0 0", "color": "#d9534f"})]),
                    html.Div(style=card_style, children=[html.H4("Mora Cartera Aprobada (0.50)", style={"margin": "0", "color": "#666", "fontSize": "14px"}), html.H2("14.31%", style={"margin": "8px 0 0 0", "color": "#2ca02c"})]),
                    html.Div(style=card_style, children=[html.H4("Tasa de Aprobación (Ventas)", style={"margin": "0", "color": "#666", "fontSize": "14px"}), html.H2("53.9%", style={"margin": "8px 0 0 0", "color": "#1b365d"})]),
                    html.Div(style=card_style, children=[html.H4("Impagos Frenados (Riesgos)", style={"margin": "0", "color": "#666", "fontSize": "14px"}), html.H2("64.5%", style={"margin": "8px 0 0 0", "color": "#1b365d"})])
                ]),
                html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "20px", "marginBottom": "20px"}, children=[
                    html.Div(style=box_style, children=[dcc.Graph(figure=fig_umbrales)]),
                    html.Div(style=box_style, children=[dcc.Graph(figure=fig_factores)])
                ]),
                html.Div(style={"backgroundColor": "white", "padding": "15px", "borderRadius": "8px"}, children=[dcc.Graph(figure=fig_mora_segmento)])
            ])
        ])
    ]),
    html.Div(style={"marginTop": "25px", "textAlign": "center", "color": "#666", "fontSize": "12px"}, children=["Misión Académica — Inteligencia Empresarial en la Era de los Datos | Declaración: Se utilizó IA generativa como apoyo en la estructura del código en Dash/Plotly."])
])

@app.callback(
    [Output("banner-decision", "children"), Output("grafico-gauge", "figure"), Output("resumen-operacion", "children")],
    [Input("btn-evaluar", "n_clicks"), Input("in-umbral", "value")],
    [State("in-ltv", "value"), State("in-score", "value"), State("in-monto", "value"), State("in-costo", "value"), State("in-edad", "value"), State("in-empleo", "value"), State("in-consultas", "value"), State("in-mora6m", "value"), State("in-estado", "value"), State("in-fab", "value")]
)
def predecir_solicitud(n_clicks, umbral, ltv, score, monto, costo, edad, empleo, consultas, mora6m, estado, fab):
    registro = fila_base.copy()
    registro["LTV"] = float(ltv)
    registro["SCORE_BURO"] = float(score)
    registro["DISBURSED_AMOUNT"] = float(monto)
    if "ASSET_COST" in registro:
        registro["ASSET_COST"] = float(costo)
    if "CUOTA_INICIAL" in registro:
        registro["CUOTA_INICIAL"] = max(0.0, float(costo) - float(monto))
    registro["EDAD"] = float(edad)
    registro["EMPLOYMENT_TYPE"] = str(empleo)
    registro["NO_OF_INQUIRIES"] = float(consultas)
    registro["DELINQUENT_ACCTS_IN_LAST_SIX_MONTHS"] = float(mora6m)
    registro["STATE_ID"] = estado
    registro["MANUFACTURER_ID"] = fab

    df_in = pd.DataFrame([registro])[columnas_modelo]
    prob_impago = float(modelo.predict_proba(df_in)[0, 1])
    rechazar = prob_impago >= umbral
    color_estado = "#d9534f" if rechazar else "#28a745"
    texto_decision = "RECHAZAR CRÉDITO (Alto Riesgo de Impago)" if rechazar else "APROBAR CRÉDITO (Riesgo Controlado)"

    banner = html.Div(style={"backgroundColor": color_estado, "color": "white", "padding": "16px", "borderRadius": "6px", "textAlign": "center", "marginBottom": "15px"}, children=[
        html.H2(texto_decision, style={"margin": "0 0 5px 0", "fontSize": "20px"}),
        html.P(f"Probabilidad estimada de impago: {prob_impago*100:.1f}% | Umbral aplicado: {umbral*100:.0f}%", style={"margin": "0", "fontSize": "15px"})
    ])

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=round(prob_impago * 100, 1),
        delta={"reference": round(umbral * 100, 1), "increasing": {"color": "#d9534f"}, "decreasing": {"color": "#28a745"}},
        number={"suffix": "%"}, title={"text": "Probabilidad de Impago vs. Umbral (%)"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color_estado}, "steps": [{"range": [0, umbral * 100], "color": "#e6f5ea"}, {"range": [umbral * 100, 100], "color": "#fbeaea"}], "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": umbral * 100}}
    ))
    fig_gauge.update_layout(height=300, margin=dict(t=45, b=10, l=25, r=25))

    cuota_ini = max(0, (costo or 0) - (monto or 0))
    accion = "Solicitar mayor cuota inicial para reducir LTV por debajo del 75% o exigir codeudor." if rechazar else "Cliente cumple política de riesgo; habilitar aprobación y desembolso."
    resumen = html.Div([
        html.H4("Diagnóstico Operativo (Riesgos y Ventas)", style={"marginTop": "0", "color": "#1b365d"}),
        html.P(f"• Cuota inicial estimada: ${cuota_ini:,.0f} | Relación LTV: {ltv}%"),
        html.P(f"• Score Buró: {score} | Consultas recientes: {consultas} | Mora 6M: {mora6m}"),
        html.P(html.Strong(f"• Recomendación: {accion}"), style={"marginBottom": "0"})
    ])
    return banner, fig_gauge, resumen

if __name__ == "__main__":
    app.run(debug=False)
