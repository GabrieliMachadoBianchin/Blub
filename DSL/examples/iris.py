# Gerado automaticamente pelo Blub.

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ======================================================================
# Dados: iris
# ======================================================================
df = pd.read_csv('iris.csv')
print(df.shape)
target = 'species'
features = [c for c in df.columns if c != target]
df = df.dropna(subset=[target])    # linhas sem alvo não servem para treinar
y = df[target]
X = df[features].copy()

# ======================================================================
# Pré-processamento
# ======================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
cols = X_train.select_dtypes("number").columns
fill_values = X_train[cols].mean()
X_train[cols] = X_train[cols].fillna(fill_values)
X_test[cols] = X_test[cols].fillna(fill_values)
cols = X_train.select_dtypes("number").columns
to_float = {c: "float64" for c in cols}
X_train = X_train.astype(to_float)
X_test = X_test.astype(to_float)
scaler = StandardScaler().fit(X_train[cols])
X_train[cols] = scaler.transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])

# ======================================================================
# Modelo: rf
# ======================================================================
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

# ======================================================================
# Modelo: vizinhos
# ======================================================================
vizinhos = KNeighborsClassifier(n_neighbors=5)

# ======================================================================
# Treino: rf
# ======================================================================
rf.fit(X_train, y_train)

# ======================================================================
# Treino: vizinhos
# ======================================================================
vizinhos.fit(X_train, y_train)

# ======================================================================
# Avaliação: rf
# ======================================================================
pred_rf = rf.predict(X_test)
print(f"[rf] accuracy: {accuracy_score(y_test, pred_rf):.4f}")
print(f"[rf] f1: {f1_score(y_test, pred_rf, average='macro', zero_division=0):.4f}")

# ======================================================================
# Avaliação: vizinhos
# ======================================================================
pred_vizinhos = vizinhos.predict(X_test)
print(f"[vizinhos] accuracy: {accuracy_score(y_test, pred_vizinhos):.4f}")
print(f"[vizinhos] f1: {f1_score(y_test, pred_vizinhos, average='macro', zero_division=0):.4f}")
