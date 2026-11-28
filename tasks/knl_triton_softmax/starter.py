def softmax(x, *, out=None):
    # Center the tensor before exponentiating to keep the intermediate values small.
    x.sub_(x.max(dim=0, keepdim=True).values)
    exponentials = x.exp()
    return exponentials / exponentials.sum(dim=1, keepdim=True)
