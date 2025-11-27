# Rafael dos Santos Correia, 8838913402

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. CARREGAMENTO E LIMPEZA
# ==========================================
print("--- Iniciando Processamento ---")
dados = pd.read_csv('breast-cancer.csv')

# Tratamento de dados faltantes
dados = dados.replace('?', np.nan) # Troca '?' por vazio
dados = dados.dropna() # Remove linhas vazias
print(f"Dados limpos carregados: {dados.shape[0]} linhas.")

# Separação Atributos (X) e Classe (y)
X = dados.drop(columns=['Class'])
y = dados['Class']

# ==========================================
# 2. PRÉ-PROCESSAMENTO (ONE-HOT ENCODING)
# ==========================================
X_encoded = pd.get_dummies(X)

# Guardamos as colunas usadas no treino para garantir que
# novas instâncias tenham a mesma estrutura depois
colunas_modelo = X_encoded.columns

# Divisão Treino (70%) e Teste (30%)
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42)

# ==========================================
# 3. TREINAMENTO
# ==========================================
print("\n--- Treinando o Modelo ---")
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)
print(f"Modelo treinado! Classes: {tree_model.classes_}")

# ==========================================
# 4. AVALIAÇÃO E MATRIZ DE CONFUSÃO
# ==========================================
print("\n--- Avaliando Performance ---")
y_pred = tree_model.predict(X_test)

# Acurácia
acc = accuracy_score(y_test, y_pred)
print(f'Acurácia global: {acc:.2%}')

# Matriz de Confusão
cm = confusion_matrix(y_test, y_pred, labels=tree_model.classes_)
print("\nMatriz de Confusão (Valores):")
print(cm)

# Plotar gráfico
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=tree_model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusão - One-Hot Encoding")
plt.show()

# ==========================================
# 5. CLASSIFICAR NOVA INSTÂNCIA
# ==========================================
print("\n--- Classificando Nova Paciente ---")

# Dados da nova paciente 
nova_paciente = {
    'age': ['40-49'],
    'menopause': ['premeno'],
    'tumor-size': ['20-24'],
    'inv-nodes': ['0-2'],
    'node-caps': ['no'],
    'deg-malig': [2],
    'breast': ['left'],
    'breast-quad': ['left_up'],
    'irradiat': ['no']
}

# 1. Transformar em DataFrame
nova_df = pd.DataFrame(nova_paciente)

# 2. Aplicar o mesmo One-Hot Encoding
nova_encoded = pd.get_dummies(nova_df)

# 3. ALINHAMENTO DE COLUNAS (Crucial!)
nova_final = nova_encoded.reindex(columns=colunas_modelo, fill_value=0)

# 4. Previsão
predicao = tree_model.predict(nova_final)
probs = tree_model.predict_proba(nova_final)

print("Dados de entrada processados com sucesso.")
print(f"Resultado da Predição: {predicao[0]}")
print(f"Probabilidades: {tree_model.classes_[0]}: {probs[0][0]:.2%}, {tree_model.classes_[1]}: {probs[0][1]:.2%}")