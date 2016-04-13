Use the [Keras](http://keras.io/layers/recurrent/#lstm) library initially (potentially move to TensorFlow later on). The following sample code comes from ["Predicting sequences of vectors (regression) in Keras using RNN - LSTM"](http://danielhnyk.cz/predicting-sequences-vectors-keras-using-rnn-lstm/):

```python
from keras.models import Sequential  
from keras.layers.core import Dense, Activation, Droupout  
from keras.layers.recurrent import LSTM


model = Sequential()  
model.add(LSTM(5, 300, return_sequences=True))  
model.add(LSTM(300, 500, return_sequences=True))  
model.add(Dropout(0.2))  
model.add(LSTM(500, 200, return_sequences=False))  
model.add(Dropout(0.2))  
model.add(Dense(200, 3))  
model.add(Activation("linear"))

# Use our own loss function here instead of "mean_squared_error", etc. (see below)  
model.compile(loss="mean_squared_error", optimizer="rmsprop")  
```

We need to choose a custom [loss function](http://keras.io/objectives/). Pass a custom loss function with a prototype [like these](https://github.com/fchollet/keras/blob/master/keras/objectives.py) to `model.compile(...)`.

We won't need to compute the derivative of the function since [Keras will do it automatically](http://stackoverflow.com/a/35344963/2708484).

That sample code does not account for the full architecture of the LSTM.

## Relevant sources
- https://d1b10bmlvqabco.cloudfront.net/attach/iicl1y199833v4/ie3efsaul1h3xo/imy1cf01u48s/slides_nuy_rnn_pdf.pdf
- http://andrew.gibiansky.com/blog/machine-learning/speech-recognition-neural-networks/
- http://www.cs.toronto.edu/~fritz/absps/RNN13.pdf