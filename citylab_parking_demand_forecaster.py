import math
# (hour, is_weekend, event_nearby, occupied_spaces)  capacity = 400
HISTORY = [(h, w, e, max(20, int(400 * f)))
           for h, f in [(6,.15),(7,.30),(8,.55),(9,.82),(10,.90),(11,.88),(12,.80),
                        (13,.78),(14,.75),(15,.72),(16,.78),(17,.85),(18,.70),(19,.55),(20,.40),(21,.25)]
           for w, e in [(0,0)]]
HISTORY += [(10,1,0,180),(12,1,0,260),(18,1,1,385),(19,1,1,395),(17,0,1,370),(9,1,0,150)]
CAPACITY = 400

def features(h, weekend, event):
    return [1.0, math.sin(2*math.pi*h/24), math.cos(2*math.pi*h/24), weekend, event]

def solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col])); M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                M[r] = [v - f * M[col][k] for k, v in enumerate(M[r])]
    return [M[i][n] / M[i][i] for i in range(n)]

def fit(data):
    X = [features(h, w, e) for h, w, e, _ in data]; y = [o for *_, o in data]
    n = len(X[0])
    A = [[sum(X[k][i]*X[k][j] for k in range(len(X))) + (1e-6 if i == j else 0)
          for j in range(n)] for i in range(n)]
    b = [sum(X[k][i]*y[k] for k in range(len(X))) for i in range(n)]
    beta = solve(A, b)
    preds = [sum(beta[j]*x[j] for j in range(n)) for x in X]
    rmse = math.sqrt(sum((p-o)**2 for p, o in zip(preds, y)) / len(y))
    return beta, rmse

def price(occupancy_ratio, base=40):
    if occupancy_ratio < 0.6: return base
    if occupancy_ratio < 0.8: return int(base * 1.5)
    if occupancy_ratio < 0.95: return int(base * 2.2)
    return int(base * 3.0)

def main():
    beta, rmse = fit(HISTORY)
    print(f"Model fitted on {len(HISTORY)} observations, RMSE = {rmse:.1f} spaces")
    print("\nForecast: tomorrow (weekday, evening event)")
    print(f"{'Hour':<6}{'Forecast':>10}{'Occupancy':>11}{'Price/hr':>10}  Note")
    for h in range(6, 22):
        event = 1 if h >= 17 else 0
        pred = sum(beta[j]*f for j, f in enumerate(features(h, 0, event)))
        pred = max(0, min(CAPACITY * 1.15, pred)); ratio = pred / CAPACITY
        note = "OVERFLOW RISK" if ratio > 0.95 else "nearly full" if ratio > 0.85 else ""
        print(f"{h:02d}:00 {pred:>9.0f}{ratio*100:>10.0f}%{price(ratio):>9}Rs  {note}")

if __name__ == "__main__":
    main()
