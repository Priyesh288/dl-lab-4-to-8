from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense
import numpy as np

X = np.random.rand(100, 10, 1)
y = np.random.rand(100, 1)

def train(model_layer, name):
    model = Sequential()
    model.add(model_layer(32, input_shape=(10,1)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=3, batch_size=16)
    print(name, "Done")

train(SimpleRNN, "RNN")
train(LSTM, "LSTM")
train(GRU, "GRU")
