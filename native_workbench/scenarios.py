"""Deterministic gas demand and weather for four Australian climate archetypes."""

from datetime import datetime, timedelta, timezone
from math import cos, exp, sin, tau

CLIMATES = {
    "Melbourne · temperate oceanic": (14.8, 6.4, 4.7, 65, 14, 16.5, .3),
    "Brisbane · humid subtropical": (20.8, 5.0, 4.0, 69, 12, 16, 1.1),
    "Hobart · cool maritime": (12.4, 5.8, 3.8, 70, 17, 17, 2.0),
    "Canberra · cool inland": (13.6, 8.7, 7.2, 57, 11, 16.5, 2.7),
}
CONNECTIONS = {
    "Residential space heating": "Detached home with hot water, morning and evening peaks, and weather-sensitive heating.",
    "Hospital / care facility": "Continuous institutional load with hot water, heating and a stable overnight base.",
    "Restaurant / hospitality": "Commercial kitchen with lunch and dinner peaks, weekend uplift and modest heating.",
    "Industrial batch process": "Irregular production runs, planned maintenance and weak weather sensitivity.",
}
FIELDS = {
    "demand_gj_h": "Gas demand (GJ/h)",
    "temperature_c": "Temperature (°C)",
    "apparent_temperature_c": "Apparent temperature (°C)",
    "relative_humidity_pct": "Humidity (%)",
    "wind_kmh": "Wind (km/h)",
    "heating_degree_c": "Heating degree (°C)",
    "hour": "Hour of day",
    "event_state": "Operating state (0/1)",
}


def pulse(hour, centre, width):
    distance = abs(hour - centre)
    return exp(-.5 * (min(distance, 24 - distance) / width) ** 2)


def connection_demand(connection, index, hour, weekday, heating, texture):
    weekend = weekday >= 5
    if connection == "Residential space heating":
        state = weekend or 5 <= hour <= 9 or 16 <= hour <= 23
        water = .0028 + .012 * pulse(hour, 7, 1.15) + .016 * pulse(hour, 19, 1.45)
        return state, (water + .0047 * heating * (1.10 if weekend else 1)) * (1 + .035 * texture)
    if connection == "Hospital / care facility":
        water = .24 + .34 * pulse(hour, 7, 1.8) + .25 * pulse(hour, 18, 2.2)
        return True, (1.25 + water + .118 * heating) * (1 + .018 * texture)
    if connection == "Restaurant / hospitality":
        state = 6 <= hour <= 23
        meals = .22 * pulse(hour, 12.5, 1.5) + .34 * pulse(hour, 19, 1.9)
        day_factor = 1.18 if weekend else (.82 if weekday == 0 else 1)
        demand = .035 + (1 if state else .16) * (.045 + meals + .012 * heating)
        return state, demand * day_factor * (1 + .025 * texture)
    day = index // 24
    block = day // 21 % 4
    cycle, on = [(73, 51), (91, 63), (82, 46), (67, 49)][block]
    state = day % 113 < 107 and (index + block * 9) % cycle < on
    production = 14.5 * (1 + .035 * sin(tau * (hour - 6) / 24)) if state else 1.35
    return state, (production + .045 * heating) * (1 + .012 * texture)


def generate(climate, connection, days=90, scale=1, start=None):
    mean, seasonal, diurnal, humidity_base, wind_base, balance, phase = CLIMATES[climate]
    start = start or datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    memory = mean
    for index in range(days * 24):
        stamp = start + timedelta(hours=index)
        day = (stamp.date() - stamp.date().replace(month=1, day=1)).days + 1
        hour = stamp.hour
        daily = diurnal * cos(tau * (hour - 15) / 24)
        synoptic = 1.75 * sin(tau * day / 9.7 + phase) + .85 * sin(tau * day / 4.3 + phase * .7)
        front = max(0, sin(tau * (day + phase * 3) / 18.5))
        temperature = mean + seasonal * cos(tau * (day - 18) / 365.2425) + daily + synoptic - 2.6 * front**7
        memory = .78 * memory + .22 * temperature if index else temperature
        heating = max(0, balance - (.62 * temperature + .38 * memory))
        humidity = min(96, max(28, humidity_base - daily * 2.1 + 8 * sin(tau * day / 6.4 + .8) + front * 7))
        wind = min(36, max(2, wind_base + 4.2 * sin(tau * day / 5.6 + phase) + 2.1 * cos(tau * hour / 24)))
        apparent = temperature - max(0, (wind - 10) * .055) + (humidity - 60) * .012
        texture = .62 * sin(index * .73 + phase) + .38 * sin(index * .117 + 1.4)
        state, demand = connection_demand(connection, index, hour, stamp.weekday(), heating, texture)
        rows.append({
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "demand_gj_h": round(max(0, demand * scale), 5),
            "temperature_c": round(temperature, 3),
            "apparent_temperature_c": round(apparent, 3),
            "relative_humidity_pct": round(humidity, 2),
            "wind_kmh": round(wind, 2),
            "heating_degree_c": round(max(0, balance - temperature), 3),
            "thermal_heating_index": round(heating, 3),
            "hour": hour,
            "weekend": int(stamp.weekday() >= 5),
            "event_state": int(state),
        })
    return rows
