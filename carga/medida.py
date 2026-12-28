def erro(real, previsto):
    """Erro percentual ponderado pelo consumo (WAPE): soma das diferenças dividida pela soma do real."""
    v = real.notna() & previsto.notna()
    return float((real[v] - previsto[v]).abs().sum() / real[v].sum())
