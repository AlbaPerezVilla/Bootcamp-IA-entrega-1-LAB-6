## SCRIPT ENTREGA 1 LAB 6 

if __name__ == '__main__':
    ## Necesitamos comprobar que versión de python se está utilizando porque gensim y tensor flow no funcionan en python 3.14, tenemos descargado también la versión 3.11
    import sys
    print("Versión de Python en uso:", sys.version)
    print("Ruta del intérprete:", sys.executable)

    import pandas as pd
    ## Cargamos los datos del dataset
    file_path = r"C:\Users\albap\OneDrive\Escritorio\Bootcamp IA\SPRINT 2\Lab 6\tmdb_5000_movies.csv"
    df_dataset = pd.read_csv(file_path,encoding = 'latin-1')

    # Importante ver cómo es el dataset para poder trabajar con él
    print(df_dataset.head())

    ## Limpieza de datos
    # Eliminamos columnas innecesarias (solo queremos el titulo, la sinopsis y el genero)
    df_dataset = df_dataset[[ 'title','overview', 'genres']] 

    print("\n datset después de quitar las columnas no necesarias \n",df_dataset)
    # Verificamos cuántas filas tienen sinopsis vacía o nula
    print("Filas con sinopsis nula antes de limpiar:", df_dataset.isnull().sum())

    # Eliminamos las filas con sinopsis o genero vacío o nulo
    df_dataset = df_dataset.dropna()

    # Verificamos después de limpiar
    print("Filas con sinopsis nula después de limpiar:", df_dataset.isnull().sum())

    ## Procesar la columna genres usando la función que indican en el enunciado
    # La columna 'genres' viene como texto JSON, por ejemplo:
    #   "[{'id': 28, 'name': 'Action'}, {'id': 12, 'name': 'Adventure'}]"
    # Queremos extraer solo el primer género como "género principal".
    import ast
    def get_main_genre(genre_str):
        """
        Convierte el texto JSON de la columna 'genres' en una lista de diccionarios
        y devuelve el nombre del primer género.
        """
        try:
            genres = ast.literal_eval(genre_str)  # Convertir string JSON a lista
            if len(genres) > 0:
                return genres[0]['name']  # Extraer el primer género
            else:
                return None
        except (ValueError, SyntaxError):
            return None

    # Crear una nueva columna con el género principal
    df_dataset['main_genre'] = df_dataset['genres'].apply(get_main_genre)

    # Verificar el resultado
    print(df_dataset[['title', 'main_genre']].head(10))

    ## Preprocesamient de texto
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    # Descargar recursos necesarios de NLTK con descargarlo una vez basta
    #nltk.download('stopwords') # palabras irrelevantes, conjunciones y articulos
    #nltk.download('wordnet')
    #nltk.download('omw-1.4')

    # Definimos el lematizador y las stopwords en inglés y algunas personalizadas
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    custom_stopwords = {'movie', 'film', 'story', 'character'}
    stop_words = stop_words.union(custom_stopwords)

    def preprocess_text(text):
        """
        Limpia y normaliza una sinopsis de texto.
        """
        # Controlar si el texto es nulo
        if not isinstance(text, str):
            return ''
        # Minúsculas
        text = text.lower()
        # Eliminamos caracteres especiales y números
        text = re.sub(r'[^a-z\s]', '', text)
        # Tokenización --> Consiste en dividir el texto en palabras individuales.
        tokens = text.split()
        # Eliminamos stopwords y aplicamos lematización --> reduce las palabras a su raíz
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
        return ' '.join(tokens)

    # Aplicamos la función a todas las sinopsis
    df_dataset['clean_overview'] = df_dataset['overview'].apply(preprocess_text)

    print(df_dataset.head(10)) # Visualizamos el cambio de los mensajes 


    ## Presentación numérica word embeddings 
    # Convertimos las sinopsis limpias en vectores numéricos.
    # Usaremos el modelo preentrenado GloVe (100 dimensiones),
    # disponible en Gensim bajo el nombre "glove-wiki-gigaword-100".
    import gensim.downloader as api # Para representar las películas en un espacio numérico (word embeddings)

    # Cargamos un modelo de embeddings preentrenado (más ligero que GoogleNews)
    model = api.load("glove-wiki-gigaword-100")  # 100 dimensiones

    ## Obtener los embeddings de cada sinopsis, se convierte cada sinopssis en un vector promediando los embeddings de las palabras que contiene
    import numpy as np

    def get_sentence_vector(tokens, model):
        """
        Convierte una sinopsis en un vector promedio de embeddings.
        """
        # Guardamos los vectores válidos (palabras que existen en el vocabulario del modelo) si hay palabras que no existen en el vocabulario las omitimos
        valid_words = [model[word] for word in tokens if word in model.key_to_index]
        if not valid_words:
            return np.zeros(model.vector_size)
        # Promedio de todos los embeddings de las palabras de la sinopsis
        return np.mean(valid_words, axis=0)

    # Calculamos el vector de cada sinopsis
    df_dataset['vector'] = df_dataset['clean_overview'].apply(lambda x: get_sentence_vector(x, model))

    ## Construcción del modelo LSTM
    # Tokenización y padding para LSTM
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split

    # Tokenizamos las sinopsis limpias
    tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>") #indicamos un número máximo de palabras
    tokenizer.fit_on_texts(df_dataset['clean_overview'])
    sequences = tokenizer.texts_to_sequences(df_dataset['clean_overview'])

    # Igualamos la longitud de las secuencias
    max_len = 100  # puedes ajustarlo según la longitud promedio
    X = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    # Codificamos los géneros
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df_dataset['main_genre'])
    y = to_categorical(y)  # one-hot encoding para clasificación multiclase

    # Dividimos en entrenamiento y validación
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    ## Construcción del modelo LSTM
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

    # Parámetros
    embedding_dim = 100
    num_classes = y.shape[1]

    model = Sequential([
        Embedding(input_dim=10000, output_dim=embedding_dim, input_length=max_len),
        LSTM(128, return_sequences=False), # Capa LSTM
        Dropout(0.5),
        Dense(64, activation='relu'), # Capa densa con activación ReLU
        Dropout(0.5), # Para prevenir sobreajuste
        Dense(num_classes, activation='softmax') # Capa de sálida softmax para clasificación de generos
            ])

    model.compile(
        loss='categorical_crossentropy', # Cross entropy para manejar el desequilibrio de clases
        optimizer='adam', # Optimizador Adam para entrenar el modelo 
        metrics=['accuracy']
    )

    model.summary()

    ## entrenamiento con ponderación de clases
    from sklearn.utils.class_weight import compute_class_weight
    import numpy as np

    # Calculamos pesos de clase
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(np.argmax(y_train, axis=1)),
        y=np.argmax(y_train, axis=1)
    )   
    class_weights = dict(enumerate(class_weights))

    # Entrenamos
    history = model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=64,
        validation_data=(X_val, y_val),
        class_weight=class_weights
    )

    ## Optimización del modelo
    from tensorflow.keras.optimizers import Adam

    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(learning_rate=0.001),
        metrics=['accuracy']
    )

    ## Evaluación y comparación
    from sklearn.metrics import classification_report, confusion_matrix
    import numpy as np

    # Predicciones
    # Usamos los datos de validación para evaluar
    y_pred_probs = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)


    # Comprobación del número de clases detectadas
    print(f"\nNúmero de clases reales: {len(np.unique(y_true_classes))}")
    print(f"Número de clases predichas: {len(np.unique(y_pred_classes))}")
    print(f"Número de clases del LabelEncoder: {len(label_encoder.classes_)}")

    # Convertimos las clases a strings válidos y sustituimos posibles None
    label_classes = [str(cls) if cls is not None else "Unknown" for cls in label_encoder.classes_]

    # Filtramos solo las clases realmente presentes y que existen en el LabelEncoder
    valid_classes = [i for i in np.unique(np.concatenate((y_true_classes, y_pred_classes))) 
                    if i < len(label_encoder.classes_)]

    # Generamos nombres seguros (sin None)
    target_names_safe = [label_encoder.classes_[i] for i in valid_classes]

    # Classification report robusto
    print("\n Classification Report:\n")
    print(classification_report(
        y_true_classes,
        y_pred_classes,
        labels=valid_classes,
        target_names=target_names_safe,
        zero_division=0
    ))


    