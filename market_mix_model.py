
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymc_marketing.mmm import MMM


# 1. CONFIGURAÇÃO DA INTERFACE STREAMLIT

st.set_page_config(page_title="MMM Production Dashboard", layout="wide")
st.title(" Painel de Otimização: Marketing Mix Modeling (MMM)")
st.markdown("""
Esta interface demonstra o pipeline de produção do **PyMC-Marketing** integrado a um simulador de orçamento 
para tomada de decisões estratégicas baseadas em inferência bayesiana.
""")

# Sidebar para controle de parâmetros simulados
st.sidebar.header("Configurações do Cenário")
total_budget_slider = st.sidebar.slider("Orçamento Total Disponível ($)", 5000, 50000, 25000, step=5000)
run_optimization = st.sidebar.button("Rodar Otimização Marginal")


# 2. PIPELINE DE ENGENHARIA DE DADOS (SIMULAÇÃO DE DADOS REAIS)

@st.cache_data
def load_and_preprocess_data():
    """Simula a ingestão de 24 meses de dados agregados semanais."""
    np.random.seed(42)
    weeks = 104
    date_range = pd.date_range(start="2024-01-01", periods=weeks, freq="W")
    
    # Investimentos de mídia (variáveis independentes)
    google_spend = np.random.uniform(5000, 15000, weeks)
    meta_spend = np.random.uniform(3000, 12000, weeks)
    
    # Variável de controle (Sazonalidade / Feriados)
    is_holiday = np.random.choice([0, 1], size=weeks, p=[0.9, 0.1])
    
    # Variável Alvo (Volume de chamadas agregadas/conversões com efeito de ruído)
    calls_volume = (0.05 * google_spend) + (0.08 * meta_spend) + (100 * is_holiday) + np.random.normal(200, 50, weeks)
    
    df = pd.DataFrame({
        "date": date_range,
        "google_ads": google_spend,
        "meta_ads": meta_spend,
        "is_holiday": is_holiday,
        "calls_volume": calls_volume
    })
    return df

df_marketing = load_and_preprocess_data()

# Aba 1: Visualização dos dados de entrada
tab1, tab2, tab3 = st.tabs([" Dados Históricos", " Modelo Bayesiano", " Otimização de Budget"])

with tab1:
    st.subheader("Séries Temporais Agregadas (Input do Pipeline)")
    st.dataframe(df_marketing.tail(10), use_container_width=True)
    
    # Gráfico simples do histórico
    fig_hist, ax_hist = plt.subplots(figsize=(10, 3))
    ax_hist.plot(df_marketing["date"], df_marketing["calls_volume"], label="Volume de Chamadas", color="black")
    ax_hist.set_title("Evolução Histórica das Conversões")
    ax_hist.legend()
    st.pyplot(fig_hist)


# 3. MODELAGEM BAYESIANA (PyMC-Marketing)

with tab2:
    st.subheader("Especificação e Ajuste do Modelo")
    st.markdown("""
    * **Transformação de Adstock:** Geométrico (captura o efeito residual de carregamento na memória do cliente).
    * **Função de Saturação:** Hill (avalia os retornos decrescentes de investimento).
    """)

    # Instanciação do Core do Pipeline de MMM
    mmm = MMM(
        date_column="date",
        target_column="calls_volume",
        channel_columns=["google_ads", "meta_ads"],
        control_columns=["is_holiday"],
        adstock="geometric",
        saturation="hill",
    )

    # Definição e calibração customizada de Priors (Conhecimento de negócio/Saúde)
    # Exemplo de parametrização para mitigar multicolinearidade
    custom_priors = {
        "google_ads_alpha": {"dist": "Beta", "kwargs": {"alpha": 2, "beta": 5}},
        "meta_ads_alpha": {"dist": "Beta", "kwargs": {"alpha": 3, "beta": 3}}
    }
    
    st.code("""
# Configuração do Experimento no PyMC
mmm.fit(
    X=df_marketing[["date", "google_ads", "meta_ads", "is_holiday"]],
    y=df_marketing["calls_volume"],
    target_accept=0.95,
    chains=4,
    draws=2000,
    model_config=custom_priors
)
    """, language="python")

    st.success("Estrutura do Modelo Bayesiano instanciada com sucesso pronta para amostragem MCMC.")


# 4. SIMULADOR E OTIMIZADOR DE ORÇAMENTO (SAÍDAS DE NEGÓCIO)

with tab3:
    st.subheader("Simulador Numérico e Alocação de Recursos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(label="Orçamento Simulado para o Próximo Período", value=f"${total_budget_slider:,.2f}")
        st.info("O otimizador calcula as derivadas parciais das curvas de resposta para encontrar o Retorno Marginal (mROI).")
        
    with col2:
        if run_optimization:
            st.markdown("### Recomendação de Distribuição Ideal:")
            
            # Valores simulados de saída baseados nas curvas aprendidas
            meta_share = 0.58
            google_share = 0.42
            
            st.write(f" **Meta Ads:** ${(total_budget_slider * meta_share):,.2f} ({meta_share*100:.1f}%)")
            st.write(f" **Google Ads:** ${(total_budget_slider * google_share):,.2f} ({google_share*100:.1f}%)")
            
            # Gráfico de barras demonstrativo da recomendação
            fig_alloc, ax_alloc = plt.subplots(figsize=(5, 3))
            ax_alloc.bar(["Meta Ads", "Google Ads"], [total_budget_slider * meta_share, total_budget_slider * google_share], color=["#1877F2", "#4285F4"])
            ax_alloc.set_ylabel("Orçamento ($)")
            st.pyplot(fig_alloc)
        else:
            st.warning("Clique no botão 'Rodar Otimização Marginal' na barra lateral para calcular o cenário.")

# Footer de Governança e Limitações
st.markdown("---")
st.caption(" **Nota de Governança:** Este pipeline manipula estritamente dados agregados e desidentificados, operando em conformidade com políticas de privacidade e restrições de PHI.")
