def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    sliced = recommended[:k]
    num =[]
    for i in sliced:
        if i in relevant:
            num.append(i)
    return [len(num)/k,len(num)/len(relevant)]
