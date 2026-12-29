"""Two-regime demand forecasts for intermittent industrial loads."""

from itertools import groupby

import numpy as np


def regime_forecast(demand, start, horizon, duration_aware=False):
    from hmmlearn.hmm import GaussianHMM

    history = demand[max(0, start - 24 * 180):start]
    scale = np.std(history)
    if scale <= np.finfo(float).eps * max(1.0, np.max(np.abs(history))):
        raise ValueError("Two operating states require variation in the training demand.")
    centre = np.mean(history)
    values = ((demand - centre) / scale).reshape(-1, 1)
    train = values[start - len(history):start]
    low, high = np.quantile(train, [.2, .8])
    if low == high:
        low, high = train.min(), train.max()
    model = GaussianHMM(n_components=2, covariance_type="diag", min_covar=.001, n_iter=70,
                        random_state=42, init_params="", implementation="log")
    model.startprob_ = np.array([.5, .5])
    model.transmat_ = np.array([[.97, .03], [.03, .97]])
    model.means_ = np.array([[low], [high]])
    model.covars_ = np.full((2, 1), .15)
    model.fit(train)
    means = model.means_.ravel() * scale + centre
    if not np.isfinite(means).all() or not np.isfinite(model.transmat_).all():
        raise ValueError("Could not fit two stable operating states to this demand series.")
    on = int(np.argmax(means))
    probabilities = []
    if duration_aware:
        states = model.predict(train)
        if len(np.unique(states)) < 2:
            raise ValueError("Both operating states need to occur in the training history.")
        hazards = estimate_hazards(states, model.transmat_)
    for origin in range(start, len(demand), horizon):
        # The last posterior conditions only on meter readings available at the origin.
        available = values[max(0, origin - 24 * 30):origin]
        block = min(horizon, len(demand) - origin)
        if duration_aware:
            states = model.predict(available)
            state = int(states[-1])
            age = next((offset for offset, value in enumerate(states[::-1]) if value != state), len(states))
            probabilities.extend(duration_probabilities(hazards, state, age, on, block))
        else:
            current = model.predict_proba(available)[-1]
            for _ in range(block):
                current = current @ model.transmat_
                probabilities.append(current[on])
    probability = np.clip(np.asarray(probabilities), 0, 1)
    predicted = means[1 - on] * (1 - probability) + means[on] * probability
    return np.maximum(0, predicted), probability


def estimate_hazards(states, transition):
    # Pool durations past seven days and smooth sparse ages toward the fitted transition rate.
    max_age = 24 * 7
    exposure = np.zeros((2, max_age))
    exits = np.zeros_like(exposure)
    spans = [(state, sum(1 for _ in members)) for state, members in groupby(states)]
    for index, (state, length) in enumerate(spans[1:], start=1):
        ended = index < len(spans) - 1
        exposure[state, :min(max_age, length - int(not ended))] += 1
        exposure[state, -1] += max(0, length - int(not ended) - max_age)
        if ended:
            exits[state, min(length, max_age) - 1] += 1
    # Pool neighboring ages to avoid fitting a separate unsmoothed probability per hour.
    width = np.ones(7)
    risks = []
    for state in (0, 1):
        deaths = np.convolve(exits[state], width, mode="same")
        at_risk = np.convolve(exposure[state], width, mode="same")
        risks.append((deaths + 10 * transition[state, 1 - state]) / (at_risk + 10))
    return np.asarray(risks)


def duration_probabilities(hazards, state, age, on, horizon):
    distribution = np.zeros_like(hazards)
    distribution[state, min(age, hazards.shape[1]) - 1] = 1
    for _ in range(horizon):
        switched = (distribution * hazards).sum(axis=1)
        stayed = distribution * (1 - hazards)
        distribution[:, 0] = switched[::-1]
        distribution[:, 1:] = stayed[:, :-1]
        distribution[:, -1] += stayed[:, -1]
        yield distribution[on].sum()
