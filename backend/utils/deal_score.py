"""
Deal scoring — given a list of price results, return a 0-100 score
and a verdict label for the image analysis page.
"""
import re


def _to_int(price_str: str) -> int | None:
    if not price_str:
        return None
    digits = re.sub(r'[^\d]', '', price_str)
    return int(digits) if digits else None


def compute_deal_score(results: list[dict], price_in_image: str | None = None) -> dict:
    """
    Returns {
        'score': int 0-100,
        'verdict': str,
        'verdict_class': 'badge-green' | 'badge-yellow' | 'badge-red',
        'lowest_price': str,
        'highest_price': str,
        'avg_price': str,
        'savings': str | None,
    }
    """
    prices = [_to_int(r.get("price")) for r in results if _to_int(r.get("price"))]
    prices = [p for p in prices if p]

    if not prices:
        return {
            "score": 50,
            "verdict": "No Data",
            "verdict_class": "badge-yellow",
            "lowest_price": "N/A",
            "highest_price": "N/A",
            "avg_price": "N/A",
            "savings": None,
        }

    lowest = min(prices)
    highest = max(prices)
    avg = sum(prices) // len(prices)

    img_price = _to_int(price_in_image)

    # Score: compare image price (or average) to lowest market price
    reference = img_price if img_price else avg

    if highest == lowest:
        # All stores same price
        score = 65
    else:
        # How close is reference to lowest?
        spread = highest - lowest
        diff = reference - lowest
        ratio = diff / spread  # 0 = best deal, 1 = worst
        score = int(100 - ratio * 55)   # range 45–100
        score = max(10, min(100, score))

    savings = None
    if img_price and img_price > lowest:
        savings = "₹{:,}".format(img_price - lowest)

    if score >= 80:
        verdict = "Great Deal"
        verdict_class = "badge-green"
    elif score >= 60:
        verdict = "Fair Price"
        verdict_class = "badge-yellow"
    elif score >= 40:
        verdict = "Cheaper Elsewhere"
        verdict_class = "badge-yellow"
    else:
        verdict = "Overpriced"
        verdict_class = "badge-red"

    return {
        "score": score,
        "verdict": verdict,
        "verdict_class": verdict_class,
        "lowest_price": "₹{:,}".format(lowest),
        "highest_price": "₹{:,}".format(highest),
        "avg_price": "₹{:,}".format(avg),
        "savings": savings,
    }
