from nltk.translate.bleu_score import corpus_bleu


def bleu(hypotheses, references, max_n=4):
    references = [[reference.split()] for reference in references]  # one reference per sentence
    hypotheses = [hypothesis.split() for hypothesis in hypotheses]
    return corpus_bleu(references, hypotheses, weights=[1 / max_n] * max_n)
