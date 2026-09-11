"""v0.4.0 (PROTOCOLO_V040.md): denominador sem arbovirose, nível que acompanha
tendência e degrau, parâmetros independentes do denominador do ano monitorado e
rebuild com os parâmetros do próprio ano."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fms_canal_motor.compute_channels as cc


def test_parametros_saem_mesmo_sem_denominador():
    qs, a, b = cc._betabinom_channel_se([10, 12, 11], [1000, 1000, 1000], 0)
    assert qs == [0.0] * 5
    assert a > 0 and b > 0


def test_arbovirose_pelo_nome():
    for n in ("SINAN: Dengue", "A90 - DENGUE [DENGUE CLASSICO]", "A92.0 - FEBRE DE CHIKUNGUNYA",
              "I - Doenças infecciosas e parasitárias", "SINAN: Dengue hemorrágica"):
        assert cc._contem_arbovirose(n), n
    for n in ("XIII - Sistema osteomuscular", "Dor Osteomuscular", "V - Transtornos mentais",
              "XII - Pele e tecido subcutâneo", "IX - Aparelho circulatório"):
        assert not cc._contem_arbovirose(n), n


def _serie(fracs, n=1000, anos=(2023, 2024, 2025, 2026), ses=range(1, 53)):
    linhas, den = [], {}
    for a, f in zip(anos, fracs):
        for s in ses:
            linhas.append({"ano": a, "se": s, "casos": int(round(f * n))})
            den[(a, s)] = n
    return pd.DataFrame(linhas), den


def test_fatores_nivel_estavel_e_instavel():
    df, den = _serie([0.010, 0.011, 0.0121, 0.0133])
    m = {(r.ano, r.se): r.casos for r in df.itertuples()}
    f = cc._fatores_nivel(m, den, [2023, 2024, 2025], list(range(1, 53)), 2026)
    assert f[2025] > 1.05 and f[2023] > f[2025]          # projeta ~10%/ano acima de 2025
    df2, den2 = _serie([0.010, 0.030, 0.012, 0.011])     # epidemia em 2024: não extrapola
    m2 = {(r.ano, r.se): r.casos for r in df2.itertuples()}
    assert set(cc._fatores_nivel(m2, den2, [2023, 2024, 2025], list(range(1, 53)), 2026).values()) == {1.0}


def test_curva_crescente_limiar_acompanha():
    # 20%/ano (dentro do teto de 25%): a média fixa fica para trás e alarma toda
    # semana; o nível projetado acompanha e fica perto da mediana.
    df, den = _serie([0.010, 0.012, 0.0144, 0.01728])
    kw = dict(populations={}, base_hist_years=[2023, 2024, 2025], monitor_year=2026, denominadores=den)
    sem = cc.compute_endemic_channel(df, **kw)
    com = cc.compute_endemic_channel(df, ajuste_nivel=True, denominador_tipo="sem_arbo", **kw)
    p50_sem = sem["channels"]["2026"][10][2]
    p50_com = com["channels"]["2026"][10][2]
    assert p50_com > p50_sem
    alarmes = lambda ch: sum(z in ("epidemico", "emergencia") for z in ch["classifications"]["2026"])
    assert alarmes(com) < alarmes(sem)
    assert com["denominador"] == "sem_arbo" and com["ajuste_nivel"] is True


def test_rebuild_usa_parametros_do_proprio_ano():
    p1 = {"shape": 10.0, "rate": 990.0}      # ~1%
    p2 = {"shape": 20.0, "rate": 980.0}      # ~2%
    st = {"agravo": "X", "familia": "proporcao", "se_list": [1],
          "params": {"2025": [p1], "2026": [p2]},
          "channels": {"2025": [[1, 2, 3, 4, 5]], "2026": [[1, 2, 3, 4, 5]]},
          "raw_hist": [{"se": 1, "c2025": 10}]}
    vazio = pd.DataFrame({"ano": pd.Series(dtype=int), "se": pd.Series(dtype=int), "casos": pd.Series(dtype=int)})
    r = cc._rebuild_from_state(st, vazio, {2025: 1, 2026: 1}, 2026, denominadores={(2025, 1): 1000})
    assert 7 <= r["channels"]["2025"][0][2] <= 13       # mediana perto de 10 (1% de 1000), não de 20
