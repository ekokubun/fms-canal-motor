"""v0.3.9: duas falhas que impediam um agravo SINAN novo de aparecer com faixa.

1. cid_to_sinan só casava a subcategoria COM ponto ('A92.0'). O Maestro/IDS grava
   sem ponto ('A920'), e chikungunya, Zika, Lyme, rubéola congênita e COVID-19
   (U07.1) caíam em 'Outros' na UPA e na APS.
2. No modo incremental (o do cron), o agravo que não estava no channel_state.json
   era estimado só com o ano monitorado: nascia com years=[ano] e sem faixa.
"""
import datetime as dt
import json

import pytest

import fms_canal_motor.compute_channels as cc


@pytest.mark.parametrize("cid, esperado", [
    ("A920", "Chikungunya"),
    ("A92.0", "Chikungunya"),
    ("a920", "Chikungunya"),
    ("A928", "Zika"),
    ("A692", "Doença de Lyme"),
    ("P350", "Rubéola congênita"),
    ("U071", "COVID-19"),
    ("U072", "COVID-19 suspeito"),
    ("A90 - DENGUE [DENGUE CLASSICO]", "Dengue"),
    ("Dengue (A90)", "Dengue"),
])
def test_subcategoria_com_e_sem_ponto(cid, esperado):
    assert cc.cid_to_sinan(cid) == esperado


@pytest.mark.parametrize("cid, esperado", [
    ("A92", "Outros"),        # categoria sem subcategoria: não é chikungunya
    ("A929", "Outros"),       # febre viral por mosquito NE
    ("A150", "Tuberculose respiratória"),   # base de 3 chars continua valendo
    ("A090", "Diarréia/gastroenterite"),
    ("A27.9", "Leptospirose"),
    ("Z000", "Outros"),
    ("", "Outros"),
    (None, "Outros"),
])
def test_o_que_ja_funcionava_nao_muda(cid, esperado):
    assert cc.cid_to_sinan(cid) == esperado


# ── Agravo novo no modo incremental ───────────────────────────────────────────

ANO = cc._ano_atual
HIST = [a for a in (ANO - 3, ANO - 2, ANO - 1) if a not in cc.EXCLUDED_YEARS]


def _linhas(ano, com_chik):
    """52 SE de um ano: 200 linhas de A09 por SE e, se com_chik, 1 A920 a cada 4 SE."""
    linhas = []
    jan1 = dt.date(ano, 1, 4)
    domingo = jan1 - dt.timedelta(days=(jan1.weekday() + 1) % 7)
    ultima = 52 if ano < ANO else 10
    n = 0
    for se in range(1, ultima + 1):
        for d in range(7):
            data = (domingo + dt.timedelta(weeks=se - 1, days=d)).strftime("%d/%m/%Y")
            for _ in range(200 // 7 + (1 if d < 200 % 7 else 0)):
                n += 1
                linhas.append(f"{ano};{se};{data};30;A09;DIARREIA;1;{ano}-{n}")
            if com_chik and d == 3 and se % 4 == 0:
                n += 1
                linhas.append(f"{ano};{se};{data};30;A920;FEBRE DE CHIKUNGUNYA;1;{ano}-{n}")
    return linhas


def _csv(path, com_chik):
    cab = "ano_epi;semana_epi;data;idade;cid_codigo;cid_descricao;quantidade;atend_id"
    corpo = [linha for a in HIST + [ANO] for linha in _linhas(a, com_chik)]
    path.write_text("\n".join([cab] + corpo) + "\n", encoding="utf-8")


def test_agravo_novo_no_incremental_nasce_com_a_historia(tmp_path):
    out = tmp_path / "channel_data.json"
    # 1. Estimação completa SEM o agravo: o state não conhece chikungunya.
    _csv(tmp_path / "sem.csv", com_chik=False)
    cc.run_pipeline(str(tmp_path / "sem.csv"), 210000, str(out), monitor_year=ANO)
    state = json.loads((tmp_path / "channel_state.json").read_text(encoding="utf-8"))
    assert "SINAN: Chikungunya" not in state["channels"]

    # 2. Incremental com o agravo presente na história e no ano monitorado.
    _csv(tmp_path / "com.csv", com_chik=True)
    cc.run_pipeline(str(tmp_path / "com.csv"), 210000, str(out), monitor_year=ANO,
                    skip_channel_estimation=True)
    ch = json.loads(out.read_text(encoding="utf-8"))["channels"]["SINAN: Chikungunya"]

    assert ch["years"] == HIST + [ANO]
    total_hist = sum(r.get(f"c{a}", 0) for r in ch["raw"] for a in HIST)
    assert total_hist == 13 * len(HIST)
    # Canal raro tem se_list esparso (só as SE com caso na história): não indexar
    # por posição. Antes da v0.3.9 a faixa do ano monitorado não existia.
    assert ch["se_list"] == [s for s in range(4, 53, 4)]
    p90 = [q[4] for q in ch["channels"][str(ANO)]]
    assert len(p90) == len(ch["se_list"]) and max(p90) > 0

    # 3. O state não é reescrito pelo incremental.
    state2 = json.loads((tmp_path / "channel_state.json").read_text(encoding="utf-8"))
    assert state2 == state
