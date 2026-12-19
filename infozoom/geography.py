# -*- coding: utf-8 -*-
"""Country normalisation and continent lookup.

The optional ``country_converter`` dependency supplies comprehensive ISO/name
coverage.  A conservative built-in fallback covers common datasets and
returns ``Unknown`` rather than silently treating a country name as a
continent.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional


_FALLBACK = {
    "united states": "North America", "usa": "North America", "us": "North America",
    "canada": "North America", "ca": "North America", "mexico": "North America",
    "united kingdom": "Europe", "uk": "Europe", "gb": "Europe", "england": "Europe",
    "scotland": "Europe", "wales": "Europe", "france": "Europe", "germany": "Europe",
    "italy": "Europe", "spain": "Europe", "portugal": "Europe", "netherlands": "Europe",
    "belgium": "Europe", "switzerland": "Europe", "austria": "Europe", "poland": "Europe",
    "russia": "Europe", "ukraine": "Europe", "ireland": "Europe", "sweden": "Europe",
    "norway": "Europe", "finland": "Europe", "denmark": "Europe", "greece": "Europe",
    "czechia": "Europe", "czech republic": "Europe", "romania": "Europe", "hungary": "Europe",
    "turkey": "Asia", "türkiye": "Asia", "china": "Asia", "japan": "Asia",
    "south korea": "Asia", "korea": "Asia", "india": "Asia", "thailand": "Asia",
    "indonesia": "Asia", "malaysia": "Asia", "singapore": "Asia", "vietnam": "Asia",
    "philippines": "Asia", "israel": "Asia", "saudi arabia": "Asia", "united arab emirates": "Asia",
    "kazakhstan": "Asia", "taiwan": "Asia", "hong kong": "Asia", "nepal": "Asia",
    "australia": "Oceania", "new zealand": "Oceania", "papua new guinea": "Oceania",
    "brazil": "South America", "argentina": "South America", "chile": "South America",
    "peru": "South America", "colombia": "South America", "bolivia": "South America",
    "ecuador": "South America", "uruguay": "South America", "paraguay": "South America",
    "south africa": "Africa", "egypt": "Africa", "morocco": "Africa", "kenya": "Africa",
    "nigeria": "Africa", "ghana": "Africa", "tunisia": "Africa", "ethiopia": "Africa",
    "tanzania": "Africa", "uganda": "Africa", "algeria": "Africa", "senegal": "Africa",
    "fr": "Europe", "de": "Europe", "it": "Europe", "es": "Europe", "nl": "Europe",
    "pl": "Europe", "ru": "Europe", "jp": "Asia", "cn": "Asia", "in": "Asia",
    "kr": "Asia", "th": "Asia", "br": "South America", "ar": "South America",
    "cl": "South America", "za": "Africa", "ke": "Africa", "eg": "Africa",
    "ng": "Africa", "au": "Oceania", "nz": "Oceania",
}


COUNTRY_ALIASES = {
    "usa": "United States",
    "u.s.a.": "United States",
    "u.s.": "United States",
    "us": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "great britain": "United Kingdom",
    "czech republic": "Czechia",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "south korea": "South Korea",
    "korea": "South Korea",
    "republic of korea": "South Korea",
    "russian federation": "Russia",
    "viet nam": "Vietnam",
    "hong kong sar": "Hong Kong",
    "macao": "Macau",
}


def normalize_country(country: Optional[str]) -> str:
    """Return a canonical country name for known aliases."""
    value = str(country or "").strip()
    if not value:
        return ""
    canonical = COUNTRY_ALIASES.get(value.casefold())
    return canonical or value


def _un_region_to_continent(un_region: str) -> str:
    """Collapse UN M49 subregions into six continent labels."""
    value = str(un_region or "").strip().casefold()
    if "africa" in value:
        return "Africa"
    if value == "south america":
        return "South America"
    if any(part in value for part in ("northern america", "central america", "caribbean")):
        return "North America"
    if "asia" in value:
        return "Asia"
    if "europe" in value:
        return "Europe"
    if any(part in value for part in ("australia", "melanesia", "micronesia", "polynesia")):
        return "Oceania"
    if "antarctic" in value:
        return "Antarctica"
    return "Unknown"


@lru_cache(maxsize=512)
def country_to_continent(country: Optional[str]) -> str:
    value = str(country or "").strip()
    if not value:
        return "Unknown"
    fallback = _FALLBACK.get(value.casefold())
    if fallback:
        return fallback
    try:
        import country_converter as coco

        # country_converter's broad "continent" output may collapse North
        # and South America into one label. UNregion preserves the split and
        # is mapped to the fixed labels used by the fallback table.
        converted = coco.convert(names=value, to="UNregion")
        if isinstance(converted, str) and converted.casefold() != "not found":
            return _un_region_to_continent(converted)
    except ImportError:
        pass
    except Exception:
        pass
    return "Unknown"
