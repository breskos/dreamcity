![clustering](assets/dreamcity.png "Clustering of DreamCity data")

**Bring your fictive German city name and get latitude and longitude of it.**
![clustering](assets/clustering.png "Clustering of DreamCity data")

# Intention

With this project I had 2 intentions:
* Find relations in names of German locations, founding date and the cultures / nations there. For instance I tried to find differences in the naming of locations in the south of the German republic where the former 3 states _Großherzogtum Baden_, _Königreich Württemberg_ and _Königreich Bayern_ were located. After various clusterings of different parts of the data and predictions, I definitely found clusters there.
* Back in the days, I was also interested in establishing a small web site, where you can create your village / city / town at a place given by DreamCity. Something like social networks with virtual locations and place for your self realization.

Anyway, now I don't have the time to a) complete the research here and b) deploy the small funny game. So, the time was right to publish some parts of this work.


# How it works
Data from 12,240 German cities / towns / locations annotated with latitude and longitude (`data/locations.csv`).

1. Each name is lowercased, brackets and hyphens are removed, and it is split into character 3-grams with word boundaries [1] (e.g. ` be`, `ber`, `erl`, `rli`, `lin`, `in ` for Berlin).
2. Each distinct 3-gram occupies one dimension of a binary feature vector (scikit-learn `CountVectorizer(analyzer="char_wb", binary=True)`).
3. A neural net regressor (one hidden layer with 100 logistic neurons, Adam solver [2], activation [3]) learns to map this vector to the (lat, lng) pair.

**Overfitting is the point.** The model is trained on *all* locations without regularisation or early stopping, so it memorises the real places. A made-up name then lands near real places whose names sound alike.

On the real locations the model reaches a **mean drift of 4.29 km** (median 3.40 km, 12,237 locations).

# Play around

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[plot]'
dreamcity train        # ~30 min on a laptop; writes models/dreamcity.joblib
```

### Where is my dream city?
```bash
> dreamcity predict Müllerstadt "Bad Osterhasing"
Müllerstadt	lat: 49.26509  lng: 9.34757
Bad Osterhasing	lat: 47.85953  lng: 10.18645
```

### How well are the real places memorised?
```bash
> dreamcity eval
locations       = 12237
sum of drifts   = 52493.1 km
mean drift      = 4.29 km  (median 3.40 km)
```

### Clustering plot
```bash
> dreamcity cluster --clusters 16
```

You can also swap `data/locations.csv` for your own locations (columns: id, name, lat, lng, slug) and retrain with `dreamcity train`. Options: `dreamcity train --help`.

The trained model is not checked in (pickled scikit-learn models are not portable across versions). Training takes about half an hour.


# What else
This started as an Easter hack in 2017 and was modernised to Python 3 / current scikit-learn in 2026. If you have ideas or improvements, open an issue.

# References
[1] Neuron food on n-grams (https://en.wikipedia.org/wiki/N-gram)

[2] Diederik P. Kingma, Jimmy Ba. Adam: A Method for Stochastic Optimization (https://arxiv.org/abs/1412.6980)

[3] What is the role of activation function in neural nets? (https://www.quora.com/What-is-the-role-of-the-activation-function-in-a-neural-network)
