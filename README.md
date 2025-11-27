# Classificador de Recorrência de Câncer de Mama

Implementação de modelo de classificação binária utilizando Decision Tree para predição de recorrência de eventos em pacientes com histórico de câncer de mama.

## Metodologia

### Pipeline de Processamento

1. Carregamento e limpeza de dados (remoção de valores faltantes)
2. Codificação de variáveis categóricas via One-Hot Encoding
3. Divisão treino/teste (70/30)
4. Treinamento do modelo DecisionTreeClassifier
5. Avaliação de performance
6. Inferência em novas instâncias

### Pré-processamento

O dataset contém exclusivamente variáveis categóricas. A transformação One-Hot Encoding foi aplicada para converter atributos nominais em representação binária, evitando a introdução de ordenação artificial presente em técnicas como Label Encoding.

## Dataset

Arquivo: `breast-cancer.csv`

### Atributos

- `age`: Faixa etária
- `menopause`: Status menopausal (premeno, ge40, lt40)
- `tumor-size`: Dimensão do tumor em milímetros
- `inv-nodes`: Contagem de nódulos linfáticos axilares invadidos
- `node-caps`: Penetração capsular nodal
- `deg-malig`: Grau de malignidade (1-3)
- `breast`: Lateralidade
- `breast-quad`: Localização quadrante
- `irradiat`: Histórico de radioterapia

### Variável Alvo

- `Class`: no-recurrence-events | recurrence-events

## Resultados

### Performance do Modelo

- Acurácia: 73.81%
- Instâncias após limpeza: 277
- Split: 70% treino, 30% teste

### Matriz de Confusão

```
                    Predito
                    Neg    Pos
Real    Neg         50     6
        Pos         16     12
```

## Requisitos

```
pandas>=2.3.0
numpy>=2.3.0
matplotlib>=3.10.0
scikit-learn>=1.7.0
```

## Execução

```bash
python classificador.py
```

O script executa o pipeline completo e gera:
- Métricas de avaliação no console
- Visualização da matriz de confusão
- Exemplo de classificação de nova instância

