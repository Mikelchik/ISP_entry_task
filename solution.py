import numpy as np
import matplotlib.pyplot as plt
import csv


def load_data(path='data.csv'):
    X, y = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            X.append([float(row['x1']), float(row['x2'])])
            y.append(int(row['label']))
    return np.array(X), np.array(y, dtype=float)


def load_weights(path='model_weights.npz'):
    d = np.load(path)
    return d['W1'], d['b1'], d['W2'], d['b2']


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def relu(z):
    return np.maximum(0.0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def forward(X, weights):
    W1, b1, W2, b2 = weights

    #входной слой
    Z1 = X @ W1.T + b1
    A1 = relu(Z1)

    #выходной слой
    Z2 = A1 @ W2.T + b2
    y_hat = sigmoid(Z2).ravel()

    cache = (X, Z1, A1, Z2)
    return y_hat, cache

def bce_loss(y_hat, y):
    eps = 1e-12
    y_hat = np.clip(y_hat, eps, 1 - eps) #чтобы не было y_hat = 0 и np.log(y_hat) не был бесконечностью
    return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))


def compute_gradients(X, y, weights):
    W1, b1, W2, b2 = weights
    N = len(y)

    y_hat, (X_, Z1, A1, Z2) = forward(X, weights)
    eps = 1e-12
    y_hat = np.clip(y_hat, eps, 1 - eps)

    dZ2 = (y_hat - y) / N

    dW2 = dZ2[:, None].T @ A1
    db2 = np.array([dZ2.sum()])

    dA1 = dZ2[:, None] @ W2
    dZ1 = dA1 * relu_grad(Z1)

    dW1 = dZ1.T @ X_
    db1 = dZ1.sum(axis=0)

    return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}


def gradient_check(X, y, weights, eps=1e-5):
    W1, b1, W2, b2 = [w.copy() for w in weights]
    weights_list = [W1, b1, W2, b2]
    names = ['W1', 'b1', 'W2', 'b2']

    analytic = compute_gradients(X, y, weights_list)
    results = {}

    for name, param in zip(names, weights_list):
        numerical = np.zeros_like(param)
        it = np.nditer(param, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + eps
            y_hat_p, _ = forward(X, weights_list)
            L_plus = bce_loss(y_hat_p, y)

            param[idx] = orig - eps
            y_hat_m, _ = forward(X, weights_list)
            L_minus = bce_loss(y_hat_m, y)

            numerical[idx] = (L_plus - L_minus) / (2 * eps)
            param[idx] = orig
            it.iternext()

        an = analytic[name]
        abs_diff = np.abs(an - numerical)
        rel_diff = abs_diff / (np.abs(an) + np.abs(numerical) + 1e-8) #1e-8 чтобы не делить на 0
        max_abs = abs_diff.max()
        max_rel = rel_diff.max()
        results[name] = {
            'max_abs_diff': max_abs,
            'max_rel_diff': max_rel,
            'passed': max_abs < 1e-4,
        }

    return results


def input_gradient(x, y_true, weights):
    W1, b1, W2, b2 = weights
    x = x.reshape(1, -1)

    Z1 = x @ W1.T + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2.T + b2
    y_hat = sigmoid(Z2).ravel()

    dZ2 = (y_hat - y_true)
    dA1 = dZ2[:, None] @ W2
    dZ1 = dA1 * relu_grad(Z1)
    dx = dZ1 @ W1
    return dx.ravel()


def pgd_attack(X, y, weights, lr=0.05, steps=200):
    '''
    -- Берём правильно классифицированную точку
    -- Считаем градиент loss по входу
    -- Делаем маленький шаг в направлении градиента
    -- Повторяем, пока модель не ошибётся
    '''
    N = len(X)
    y_hat, _ = forward(X, weights)
    correct_mask = (y_hat > 0.5) == y.astype(bool)

    deltas = np.zeros_like(X)
    success = np.zeros(N, dtype=bool)

    for i in range(N):
        if not correct_mask[i]:
            continue

        xi = X[i].copy()
        delta = np.zeros(2)

        best_delta = None
        for _ in range(steps):
            x_adv = xi + delta
            y_adv, _ = forward(x_adv.reshape(1, -1), weights)
            if (y_adv[0] > 0.5) != bool(y[i]):
                best_delta = delta.copy()
                break
            grad = input_gradient(x_adv, y[i], weights)
            grad_norm = np.linalg.norm(grad)
            if grad_norm < 1e-12:
                break
            delta += lr * grad / grad_norm

        if best_delta is not None:
            deltas[i] = best_delta
            success[i] = True

    return deltas, success, correct_mask


def plot_decision_boundary(X, y, weights, deltas, success, correct_mask,
                           save_path='adversarial_plot.png'):
    x_min, x_max = X[:,0].min()-0.3, X[:,0].max()+0.3
    y_min, y_max = X[:,1].min()-0.3, X[:,1].max()+0.3
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz, _ = forward(grid, weights)
    zz = zz.reshape(xx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, title, show_adv in zip(axes,
            ['Start + decision boundary',
             'Adversarial examples'],
            [False, True]):

        ax.contourf(xx, yy, zz, levels=[0, 0.5, 1],
                    colors=['#aec6e8','#f4a97a'], alpha=0.35)
        ax.contour(xx, yy, zz, levels=[0.5],
                   colors='#333333', linewidths=1.2)

        ax.scatter(X[y==0, 0], X[y==0, 1], c='#3578b5', s=14,
                   alpha=0.6, label='Class 0', zorder=3)
        ax.scatter(X[y==1, 0], X[y==1, 1], c='#d6604d', s=14,
                   alpha=0.6, label='Class 1', zorder=3)

        if show_adv:
            adv_idx = np.where(success)[0]
            X_adv = X[adv_idx] + deltas[adv_idx]
            norms = np.linalg.norm(deltas[adv_idx], axis=1)

            sc = ax.scatter(X_adv[:, 0], X_adv[:, 1],
                            c=norms, cmap='YlOrRd',
                            s=30, zorder=5, edgecolors='k',
                            linewidths=0.3, label='Adversarial')
            plt.colorbar(sc, ax=ax, label='‖δ‖₂')

            for j in adv_idx[:60]:
                ax.annotate('', xy=X[j]+deltas[j], xytext=X[j],
                            arrowprops=dict(arrowstyle='->', color='gray',
                                            lw=0.5, alpha=0.5))
            ax.set_title(f'{title}\n'
                         f'{success.sum()} successfull attacks '
                         f'{correct_mask.sum()} correct prerdictions\n'
                         f'Median value ‖δ‖₂ = {np.median(norms):.3f}')
        else:
            ax.set_title(title)

        ax.legend(fontsize=8, markerscale=1.5)
        ax.set_xlabel('x₁'); ax.set_ylabel('x₂')

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"Saved plot: {save_path}")



if __name__ == '__main__':
    print("=" * 60)
    print("Loading weights")
    print("=" * 60)
    X, y = load_data('data.csv')
    weights = load_weights('model_weights.npz')
    W1, b1, W2, b2 = weights
    print(f"X: {X.shape}, y: {y.shape}")
    print(f"W1: {W1.shape}, b1: {b1.shape}, W2: {W2.shape}, b2: {b2.shape}")

    print("\n" + "=" * 60)
    print("Verifying forward pass")
    print("=" * 60)
    y_hat, _ = forward(X, weights)
    ref = np.load('reference_predictions.npy')
    max_diff = np.abs(y_hat - ref).max()
    print(f"Max diff: {max_diff:.2e}")
    assert max_diff < 1e-5, "ERROR: bad forward pass!"
    print("Forward pass is ok (< 1e-5)")

    acc = ((y_hat > 0.5) == y.astype(bool)).mean()
    print(f"Dataset accuracy: {acc:.4f}")

    print("\n" + "=" * 60)
    print("Gradient check")
    print("=" * 60)
    idx = np.random.choice(len(X), 50, replace=False)
    gc_results = gradient_check(X[idx], y[idx], list(weights))

    all_passed = True
    for name, res in gc_results.items():
        status = 'ok' if res['passed'] else 'error'
        print(f"  {status} {name:3s}  max_abs_diff={res['max_abs_diff']:.2e}"
              f"  max_rel_diff={res['max_rel_diff']:.2e}"
              f"  {'PASS' if res['passed'] else 'FAIL'}")
        if not res['passed']:
            all_passed = False
    print("Gradients verified" if all_passed
          else "Error in gradients!")

    print("\n" + "=" * 60)
    print("Adversarial examples")
    print("=" * 60)
    deltas, success, correct_mask = pgd_attack(X, y, weights,
                                                lr=0.05, steps=300)

    norms = np.linalg.norm(deltas[success], axis=1)
    print(f"Correct predictions: {correct_mask.sum()}")
    print(f"Successfull attacks: {success.sum()}")
    print(f"‖δ‖₂ — min: {norms.min():.4f}")
    print(f"‖δ‖₂ — median: {np.median(norms):.4f}")
    print(f"‖δ‖₂ — max: {norms.max():.4f}")

    plot_decision_boundary(X, y, weights, deltas, success, correct_mask)