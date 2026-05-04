import gzip, struct, numpy as np, os

here = os.path.dirname(__file__)

def read_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
        return (data.astype(np.float32) / 255.0)

def read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)

X_train = read_images(os.path.join(here, "train-images-idx3-ubyte.gz"))
y_train = read_labels(os.path.join(here, "train-labels-idx1-ubyte.gz"))
X_test  = read_images(os.path.join(here, "t10k-images-idx3-ubyte.gz"))
y_test  = read_labels(os.path.join(here, "t10k-labels-idx1-ubyte.gz"))

np.save(os.path.join(here, "X_train.npy"), X_train)
np.save(os.path.join(here, "y_train.npy"), y_train)
np.save(os.path.join(here, "X_test.npy"),  X_test)
np.save(os.path.join(here, "y_test.npy"),  y_test)

print("X_train", X_train.shape, X_train.dtype, "min", X_train.min(), "max", X_train.max())
print("y_train", y_train.shape, y_train.dtype, "unique", np.unique(y_train))
print("X_test ", X_test.shape)
print("y_test ", y_test.shape)
