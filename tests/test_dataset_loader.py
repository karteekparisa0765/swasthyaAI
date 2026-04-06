from dataset_loader import build_class_index, stratified_split


def test_build_class_index_sorted_labels():
    samples = [("a.png", "z"), ("b.png", "a")]
    mapping = build_class_index(samples)
    assert list(mapping.keys()) == ["a", "z"]


def test_stratified_split_keeps_train_nonempty():
    samples = []
    for i in range(6):
        samples.append((f"a_{i}.png", "a"))
        samples.append((f"b_{i}.png", "b"))

    train, val, test = stratified_split(samples, val_ratio=0.2, test_ratio=0.2, seed=1)

    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0