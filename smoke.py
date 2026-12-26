"""Exercise all three networks without downloading data or pretrained weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from experiment import CLASSES, SIZES, build, evaluate, predict, tf, np
from audit import summarize

for variant, size in SIZES.items():
    tf.keras.backend.clear_session()
    net, base = build(variant, weights=None)
    assert net.input_shape == (None, size, size, 3) and not base.trainable
    value = net(tf.zeros((1, size, size, 3)), training=False)
    assert value.shape == (1, 1) and 0 <= float(value[0, 0]) <= 1

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for i, label in enumerate(CLASSES):
        path = root / "test" / label / "sample.png"
        path.parent.mkdir(parents=True)
        tf.keras.utils.save_img(path, np.full((32, 32, 3), i*128, dtype="uint8"), scale=False)
    net.save(str(root / "model.keras"))
    restored = tf.keras.models.load_model(str(root / "model.keras"), compile=False)
    predict(restored, path)
    evaluate(restored, root / "test", root / "output")
    assert (root / "output/curves.png").stat().st_size > 0
    assert "Confusion Matrix" in (root / "output/report.txt").read_text()

for name, correct, true_positive in [("B0", 3610, 1119), ("B1", 3619, 1116), ("B2", 3580, 1127)]:
    assert summarize(name)[:2] == [correct/4357, true_positive/1327]
print("Smoke checks passed")
