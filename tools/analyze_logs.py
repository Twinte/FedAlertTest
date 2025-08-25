import pandas as pd
import json
from collections import Counter

def analyze_per_cohort_performance():
    """
    Analisa o desempenho por coorte extraindo estatísticas.
    Este método é robusto e ignora linhas JSON inválidas no arquivo de log.
    """
    # 1. Caminho do arquivo atualizado conforme sua solicitação.
    cohort_log_path = "/home/johnlucas/Downloads/fedalert_fl_experiment/outputs/run_log_cohorts.jsonl"
    
    valid_data = []
    print(f"Lendo e validando o arquivo: {cohort_log_path}")
    
    try:
        with open(cohort_log_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                # Ignora linhas em branco
                if not line.strip():
                    continue
                
                # 2. Tenta decodificar cada linha como JSON, ignorando as que falham.
                try:
                    valid_data.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"AVISO: Linha inválida no arquivo de coortes (linha {i+1}) foi ignorada: {line.strip()}")
        
        if not valid_data:
            print("ERRO: Nenhuma linha JSON válida foi encontrada no arquivo de coortes.")
            return pd.DataFrame()

        # Cria o DataFrame a partir dos dados JSON válidos
        cohort_log_df = pd.DataFrame(valid_data)

    except FileNotFoundError:
        print(f"ERRO CRÍTICO: O arquivo de log de coortes não foi encontrado em '{cohort_log_path}'")
        return pd.DataFrame()

    cohort_stats = {}

    # Agrupa por coorte para analisar
    for cohort in cohort_log_df["cohort"].unique():
        cohort_data = cohort_log_df[cohort_log_df["cohort"] == cohort]

        trigger_count = cohort_data["raw_trigger_c"].sum()
        confirmation_count = cohort_data["confirmed_c"].sum()
        total_rounds = cohort_data.shape[0]
        rhat_pre_mean = cohort_data["rhat_c"].mean() if not cohort_data["rhat_c"].isna().all() else 0
        stage2_stat_mean = cohort_data["stage2_stat_c"].mean() if not cohort_data["stage2_stat_c"].isna().all() else 0
        low_hits = cohort_data["low_hits_c"].sum()
        
        confirmation_delays = cohort_data[cohort_data["confirmed_c"] == True]["round"].diff().dropna()

        cohort_stats[cohort] = {
            "trigger_count": trigger_count,
            "confirmation_count": confirmation_count,
            "total_rounds": total_rounds,
            "rhat_pre_mean": rhat_pre_mean,
            "stage2_stat_mean": stage2_stat_mean,
            "confirmation_delays": confirmation_delays.tolist(),
            "low_hits": low_hits,
        }

    cohort_stats_df = pd.DataFrame(cohort_stats).T
    cohort_stats_df = cohort_stats_df.sort_values(by="trigger_count", ascending=False)

    print("\n--- Sumário de Desempenho por Coorte ---")
    if cohort_stats_df.empty:
        print("Nenhuma estatística de coorte para exibir.")
    else:
        print(cohort_stats_df)
    
    return cohort_stats_df

def analyze_global_performance():
    """
    Analisa métricas de desempenho globais.
    """
    # 3. ATENÇÃO: Assumi que o log global está na mesma pasta. Verifique este caminho!
    log_path = "/home/johnlucas/Downloads/fedalert_fl_experiment/outputs/run_log.jsonl"

    try:
        # Usando o método de leitura robusto aqui também, por segurança.
        with open(log_path, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f if line.strip()]
        log_df = pd.DataFrame(data)

    except FileNotFoundError:
        print(f"ERRO CRÍTICO: O arquivo de log global não foi encontrado em '{log_path}'")
        return {}
    except json.JSONDecodeError as e:
        print(f"ERRO CRÍTICO: Erro de sintaxe JSON no arquivo de log global. {e}")
        return {}
        
    if log_df.empty:
        print("AVISO: O arquivo de log global está vazio ou contém apenas dados inválidos.")
        return {}

    total_triggers = log_df["raw_trigger"].sum()
    total_confirmations = log_df["confirmed"].sum()
    rhat_mean = log_df["rhat"].mean()
    stage2_stat_mean = log_df["stage2_stat"].mean()
    trigger_rounds = log_df[log_df["raw_trigger"] == True]["round"]
    confirm_rounds = log_df[log_df["confirmed"] == True]["round"]
    confirmation_delays = confirm_rounds.diff().dropna()

    print("\n--- Sumário de Desempenho Global ---")
    print(f"Total de Gatilhos (Triggers): {total_triggers}")
    print(f"Total de Confirmações: {total_confirmations}")
    print(f"Média de Rhat: {rhat_mean:.4f}")
    print(f"Média de Estatística Stage-2: {stage2_stat_mean:.4f}")
    print(f"Rodadas com Gatilhos: {trigger_rounds.tolist()}")
    print(f"Atrasos para Confirmação (em rodadas): {confirmation_delays.tolist()}")

    return {
        "total_triggers": total_triggers,
        "total_confirmations": total_confirmations,
        "rhat_mean": rhat_mean,
        "stage2_stat_mean": stage2_stat_mean,
        "confirmation_delays": confirmation_delays.tolist()
    }

def analyze_all_metrics():
    """
    Função agregadora para analisar o desempenho de coortes e global.
    """
    cohort_summary = analyze_per_cohort_performance()
    global_summary = analyze_global_performance()

    return {
        "cohort_summary": cohort_summary,
        "global_summary": global_summary
    }

if __name__ == "__main__":
    print("Iniciando análise de métricas...")
    results = analyze_all_metrics()
    print("\nAnálise concluída.")