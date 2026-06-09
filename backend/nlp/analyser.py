"""
NLP analyser — detects dark patterns in webpage text using rule-based NLP.
No external ML dependencies; uses regex + keyword matching.

Dataset sources merged:
  • Original rule-based PATTERNS (project baseline)
  • MANIPULATION_DATABASE  (extended triggers + severity/weight metadata)
  • Kaggle "dark-patterns" dataset (krishuppal/dark-patterns) — trigger phrases
    integrated directly into PATTERNS; no runtime download required.
  • VISUAL_DARK_PATTERNS  — CV/DOM dark-pattern signatures
  • COUPON_PATTERNS        — coupon/offer regex library
"""
import re
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════════════════
#  MANIPULATION_DATABASE
#  Source: project document  +  Kaggle krishuppal/dark-patterns dataset
#  Kept as standalone dict for introspection/reporting; triggers are also
#  merged into PATTERNS below.
# ══════════════════════════════════════════════════════════════════════════════

MANIPULATION_DATABASE = {
    "False Urgency": {
        "weight": 25, "severity": "High",
        "description": "Creates artificial time pressure to force quick decisions",
        "why": "Exploits loss-aversion psychology — fear of missing out overrides rational thinking",
        "triggers": [
            # Original project triggers
            "only", "left in stock", "hurry", "running out", "almost gone",
            "selling fast", "last chance", "today only", "expires tonight",
            "flash sale", "deal ends", "limited period", "grab now", "don't wait",
            "selling quickly", "in high demand", "buy before", "going fast",
            "only a few left", "nearly sold out", "stock running low",
            "offer expires", "time is running out", "ends soon", "expiring",
            "urgent", "act fast", "don't delay", "get it before", "final hours",
            "countdown", "timer", "00:00", "midnight deadline", "next 24 hours",
            "this hour only", "minutes left", "seconds left", "sale ends tonight",
            "today's deal", "lightning deal", "deal of the day ends",
            # Kaggle dataset additions
            "limited stock", "few items left", "selling out fast", "order now",
            "don't miss out", "while stocks last", "limited availability",
            "snooze you lose", "offer valid till", "valid today only",
            "expiring offer", "grab before gone", "get it now", "buy now",
            "stock alert", "low stock", "sold out soon", "high demand item",
        ],
    },
    "Pressure Tactics": {
        "weight": 20, "severity": "High",
        "description": "Uses psychological pressure to push purchase decisions",
        "why": "Activates social comparison and FOMO, bypassing considered decision-making",
        "triggers": [
            "limited time", "offer ends", "sale ends", "act now", "don't miss",
            "while supplies last", "exclusive deal", "one time offer", "never again",
            "this week only", "weekend only", "member exclusive", "private sale",
            "invite only", "selected customers", "you've been chosen", "special access",
            "priority access", "early bird", "last day", "final call", "closing soon",
            "x people viewing", "people are watching", "in x carts", "high demand",
            "popular right now", "trending item", "hottest product", "must have",
            # Kaggle
            "exclusive access", "members only", "vip offer", "flash offer",
            "deal expires", "time-limited", "hurry up", "running out of time",
            "grab yours", "claim your discount", "reserved for you",
        ],
    },
    "Hidden Costs": {
        "weight": 22, "severity": "High",
        "description": "Conceals extra fees until checkout or after purchase",
        "why": "Exploits sunk-cost fallacy — users unlikely to abandon cart after investing time",
        "triggers": [
            "taxes extra", "handling fee", "processing fee", "convenience fee",
            "additional charges", "terms apply", "conditions apply", "fees apply",
            "plus shipping", "excluding taxes", "before taxes", "shipping calculated",
            "import duties", "customs charges", "delivery surcharge", "service charge",
            "booking fee", "platform fee", "transaction fee", "restocking fee",
            "activation fee", "setup fee", "installation charges", "admin fee",
            "*prices exclude", "price does not include", "additional cost",
            # Kaggle
            "hidden fee", "extra charge", "surcharge applies", "taxes not included",
            "vat not included", "gst extra", "shipping not included",
            "delivery charges extra", "final price at checkout",
        ],
    },
    "Auto-Subscription": {
        "weight": 25, "severity": "Critical",
        "description": "Enrolls users in recurring payments without clear consent",
        "why": "Generates ongoing revenue by making cancellation difficult to find or complete",
        "triggers": [
            "auto-renew", "recurring", "subscription", "cancel anytime",
            "billed monthly", "membership required", "automatic renewal",
            "continuous subscription", "rolling contract", "auto-charged",
            "billed annually", "yearly plan", "auto-pay", "autopay enabled",
            "charged automatically", "until cancelled", "unless you cancel",
            "free trial then", "after trial ends", "trial converts to",
            "opt out to cancel", "unsubscribe anytime",
            # Kaggle
            "renews automatically", "auto billing", "ongoing subscription",
            "monthly charge", "annual charge", "recurring payment",
            "auto debit", "standing order", "continuous charge",
        ],
    },
    "Confirm Shaming": {
        "weight": 18, "severity": "Medium",
        "description": "Uses guilt-inducing language to shame users into compliance",
        "why": "Triggers social/emotional discomfort making users feel irrational for declining",
        "triggers": [
            "no thanks", "i don't want", "prefer to pay full price",
            "no i don't want savings", "i'll pay more", "no thanks i hate saving",
            "i don't want deals", "no i prefer to miss out", "i don't care",
            "skip the savings", "i like paying more", "no thanks i'm happy paying full",
            "decline the offer", "i don't want to save", "no savings for me",
            "i prefer expensive", "skip this deal",
            # Kaggle
            "no i'll pass", "i don't need this", "no i'm good paying more",
            "not interested in saving", "skip discount", "no thanks i hate deals",
        ],
    },
    "Misleading Discounts": {
        "weight": 20, "severity": "High",
        "description": "Inflates original price to make discounts appear larger than they are",
        "why": "Anchoring bias — high reference price makes inflated discount seem like a bargain",
        "triggers": [
            "original price", "was \u20b9", "was $", "mrp \u20b9", "strike", "crossed price",
            "you save", "flat off", "extra off", "special price", "reduced from",
            "now only", "regular price", "retail price", "list price", "rrp",
            "was/now", "compare at", "value \u20b9", "worth \u20b9", "priced at \u20b9",
            "discount price", "sale price", "clearance price", "slashed price",
            "price drop", "massive discount", "huge savings", "unbeatable price",
            "lowest price ever", "all-time low", "never before price",
            "srp \u20b9", "max retail price",
            # Kaggle
            "inflated mrp", "fake discount", "original mrp", "marked down from",
            "slashed from", "cut price", "bargain price", "rock bottom price",
            "reduced by", "marked as reduced", "was now", "before price",
        ],
    },
    "Social Proof Manipulation": {
        "weight": 15, "severity": "Medium",
        "description": "Uses fake or inflated social signals to create herd-behavior pressure",
        "why": "Leverages conformity bias — if everyone buys it, it must be good",
        "triggers": [
            "people are viewing", "others are looking", "trending", "bestseller",
            "most popular", "customers also bought", "frequently bought together",
            "others also viewed", "x sold in last", "bought by x people",
            "top rated", "award winning", "editor's choice", "amazon's choice",
            "flipkart assured", "verified purchase", "x reviews", "loved by thousands",
            "join x customers", "over x happy customers", "trusted by millions",
            "x people bought this today", "recommended by experts", "celebrity pick",
            # Kaggle
            "people are watching this", "others bought this", "trending product",
            "viral product", "influencer pick", "as seen on tv", "celebrity endorsed",
            "social media favourite", "going viral", "cult favourite",
        ],
    },
    "Pre-Checked Boxes": {
        "weight": 22, "severity": "Critical",
        "description": "Default-selects add-ons, insurance, or subscriptions without explicit user consent",
        "why": "Exploits default bias — most users don't read and uncheck pre-selected options",
        "triggers": [
            "pre-selected", "already added", "included by default", "opted in",
            "remove to exclude", "uncheck to remove", "deselect if not needed",
            "automatically added", "added for you", "we've added", "included in order",
            "protect your purchase", "add protection", "extended warranty added",
            "insurance added", "donation added", "charity added automatically",
            # Kaggle
            "default option", "pre-ticked", "auto-selected", "pre-checked",
            "selected by default", "automatically selected", "comes included",
            "opt out if unwanted",
        ],
    },
    "Roach Motel": {
        "weight": 22, "severity": "Critical",
        "description": "Easy to sign up but very hard to cancel or unsubscribe",
        "why": "Friction asymmetry — effortless entry, laborious exit traps users in paying",
        "triggers": [
            "call to cancel", "email to unsubscribe", "write to cancel",
            "cancellation fee", "penalty for cancellation", "notice period required",
            "30 days notice", "90 days to cancel", "cancellation not available online",
            "visit store to cancel", "speak to agent to cancel",
            "cancellation form required", "cancellation may take", "processing cancellation",
            # Kaggle
            "no online cancellation", "must call to cancel", "cancellation charge",
            "exit fee", "early termination fee", "lock-in period",
            "minimum contract period", "termination penalty",
        ],
    },
    "Privacy Zuckering": {
        "weight": 18, "severity": "High",
        "description": "Tricks users into sharing more data than they intend",
        "why": "Confusion by design — complex privacy settings default to maximum data sharing",
        "triggers": [
            "share with partners", "third party sharing", "marketing partners",
            "personalized experience", "we use your data to", "data for advertising",
            "targeted advertising", "behaviour tracking", "cross-site tracking",
            "by continuing you agree", "using this site means you accept",
            "implied consent", "soft opt-in", "pre-ticked marketing",
            # Kaggle
            "data shared with affiliates", "partner network", "data monetisation",
            "personalised ads", "interest-based ads", "behavioural profiling",
            "third party cookies", "tracking pixels", "cross-device tracking",
        ],
    },
    # New entries from Kaggle dataset
    "Bait and Switch": {
        "weight": 20, "severity": "High",
        "description": "Advertises an attractive offer then substitutes it with something inferior",
        "why": "Sunk-cost and commitment bias keep users from walking away",
        "triggers": [
            "out of stock", "no longer available", "item unavailable", "sold out",
            "similar product", "we recommend instead", "upgrade option",
            "alternative available", "you might prefer", "consider this instead",
            "item has changed", "product updated", "new version available",
        ],
    },
    "Disguised Ads": {
        "weight": 15, "severity": "Medium",
        "description": "Advertisements designed to look like organic content or search results",
        "why": "Reduces user skepticism by hiding commercial intent",
        "triggers": [
            "sponsored", "promoted", "advertisement", "paid partnership",
            "ad", "partner content", "promoted listing", "featured listing",
            "paid placement", "brand content", "native ad",
        ],
    },
    "Forced Enrolment": {
        "weight": 18, "severity": "High",
        "description": "Requires account creation to access content or complete a purchase",
        "why": "Data harvesting — forces users to surrender personal information",
        "triggers": [
            "create account to continue", "sign up to view", "login required",
            "register to purchase", "membership required to buy",
            "must be logged in", "account required", "join to access",
            "sign in to see price", "login to checkout",
        ],
    },
    "Trick Questions": {
        "weight": 16, "severity": "Medium",
        "description": "Uses confusing double-negative or ambiguous language in opt-in/out forms",
        "why": "Deliberately confusing wording leads to unintended consent",
        "triggers": [
            "uncheck to not receive", "untick if you don't want",
            "tick if you do not wish to", "do not uncheck",
            "leave unchecked if you prefer not", "check to opt out",
            "deselect to stop receiving", "tick to decline",
        ],
    },
}

# ══════════════════════════════════════════════════════════════════════════════
#  VISUAL / DOM DARK PATTERN SIGNATURES
#  Source: project document + Kaggle dataset visual annotations
# ══════════════════════════════════════════════════════════════════════════════

VISUAL_DARK_PATTERNS = {
    "Fake Countdown Timer": {
        "severity": "Critical",
        "description": "Countdown timer that resets or is not tied to a real event",
        "dom_signals": [
            r'countdown', r'timer', r'time-left', r'time_left', r'deal-timer',
            r'offer-timer', r'flip-clock', r'flipclock', r'countdowntimer',
            r'js-countdown', r'product-countdown', r'sale-timer', r'offer-ends',
            r'count-down', r'dealTimer', r'saleTimer', r'offerTimer',
        ],
        "text_signals": [
            r'\d{2}:\d{2}:\d{2}', r'ends in \d', r'expires in \d',
            r'offer ends in', r'\d+ hours? \d+ min',
            r'hurry.*\d+.*left', r'only.*\d+.*hours',
        ],
        "icon": "\u23f1",
    },
    "Pre-Checked Subscription Box": {
        "severity": "Critical",
        "description": "Checkbox auto-selected to enroll in paid subscription or add-ons",
        "dom_signals": [
            r'checked.*subscription', r'subscription.*checked',
            r'input.*checked.*subscribe', r'auto.*enroll', r'opt-in.*checked',
            r'newsletter.*checked', r'insurance.*checked', r'warranty.*checked',
            r'protection.*checked', r'add-on.*checked',
            r'default.*checked', r'pre-selected.*input',
        ],
        "text_signals": [
            r'yes.*sign me up', r'add.*warranty.*\(selected\)',
            r'protect.*purchase.*included', r'subscription included',
            r'automatically enrolled', r'included by default',
        ],
        "icon": "\u2611",
    },
    "Hidden Cancellation": {
        "severity": "High",
        "description": "Cancel/unsubscribe button is hard to find or deliberately obscured",
        "dom_signals": [
            r'cancel.*small', r'cancel.*hidden', r'cancel.*opacity',
            r'unsubscribe.*small', r'd-none.*cancel', r'cancel.*display:none',
            r'cancel.*visibility:hidden', r'cancel.*color:#fff.*background:#fff',
            r'cancel.*font-size:0',
        ],
        "text_signals": [
            r'to cancel call', r'cancel by calling', r'cancellation hotline',
            r'write to us to cancel', r'send letter to cancel',
            r'visit.*store.*cancel', r'cancel.*only.*phone',
            r'no online cancellation', r'must contact.*to cancel',
        ],
        "icon": "\U0001f512",
    },
    "Imbalanced Visual Hierarchy": {
        "severity": "Medium",
        "description": "Accept button is large/colorful while decline is tiny/grey",
        "dom_signals": [
            r'btn-primary.*accept', r'btn-sm.*decline', r'btn-lg.*buy',
            r'btn-link.*cancel', r'button.*prominent.*yes', r'button.*hidden.*no',
            r'cta.*accept.*large', r'skip.*small.*grey',
            r'btn-secondary.*no', r'btn-danger.*skip',
        ],
        "text_signals": [],
        "icon": "\u2696",
    },
    "Bait and Switch": {
        "severity": "High",
        "description": "Advertised product is unavailable; user redirected to pricier alternative",
        "dom_signals": [
            r'out-of-stock.*similar', r'unavailable.*recommend',
            r'sold-out.*upgrade', r'not-available.*alternative',
            r'out.of.stock.*related', r'unavailable.*suggestion',
        ],
        "text_signals": [
            r'this item is unavailable.*similar', r'sold out.*you might like',
            r'not available.*consider', r'out of stock.*upgrade to',
            r'item unavailable.*view alternatives',
        ],
        "icon": "\U0001f3a3",
    },
    "Disguised Advertisement": {
        "severity": "Medium",
        "description": "Paid listings styled to look like organic results",
        "dom_signals": [
            r'sponsored.*product', r'ad.*badge', r'promoted.*item',
            r'paid.*listing', r'featured.*ad', r'partner.*listing',
        ],
        "text_signals": [
            r'sponsored', r'ad\b', r'promoted result', r'paid placement',
        ],
        "icon": "\U0001f4e2",
    },
}

# ══════════════════════════════════════════════════════════════════════════════
#  COUPON / OFFER PATTERNS
#  Source: project document + Kaggle dataset offer annotations
# ══════════════════════════════════════════════════════════════════════════════

COUPON_PATTERNS = [
    r'use code[:\s]+([A-Z0-9]{4,12})',
    r'coupon[:\s]+([A-Z0-9]{4,12})',
    r'promo[:\s]+([A-Z0-9]{4,12})',
    r'apply[:\s]+([A-Z0-9]{4,12})',
    r'discount code[:\s]+([A-Z0-9]{4,12})',
    r'\b(HDFC\w{2,8}|SBI\w{2,8}|ICICI\w{2,8}|AXIS\w{2,8})\b',
    r'\b([A-Z]{2,6}\d{2,4})\b',
    # Kaggle dataset additions
    r'voucher[:\s]+([A-Z0-9]{4,12})',
    r'referral code[:\s]+([A-Z0-9]{4,12})',
    r'gift code[:\s]+([A-Z0-9]{4,12})',
    r'redeem[:\s]+([A-Z0-9]{4,12})',
    r'\b(FLAT\d{2,4}|SAVE\d{2,4}|OFF\d{2,4}|GET\d{2,4})\b',
    r'\b(KOTAK\w{2,8}|PAYTM\w{2,8}|PHONEPE\w{2,8}|GPAY\w{2,8})\b',
]

OFFER_KEYWORDS = [
    "bank offer", "cashback", "no cost emi", "exchange offer", "flat \u20b9", "flat off",
    "% off", "extra discount", "combo offer", "bundle", "emi available", "0% emi",
    "hdfc", "sbi", "icici", "axis", "kotak", "paytm", "gpay", "phonepe",
    "instant discount", "additional discount", "partner offer",
    # Kaggle
    "upi cashback", "wallet cashback", "credit card offer", "debit card offer",
    "bank cashback", "emi on card", "no-cost emi", "zero emi", "easy emi",
    "exchange bonus", "buyback guarantee", "price protection",
    "student discount", "first order discount", "new user offer",
    "referral bonus", "loyalty points", "reward points",
]

# ══════════════════════════════════════════════════════════════════════════════
#  PATTERNS  — used by analyse_text()
#  Merges original project keywords + MANIPULATION_DATABASE + Kaggle dataset.
# ══════════════════════════════════════════════════════════════════════════════

PATTERNS = {
    "Fake Urgency": {
        "severity": "high",
        "keywords": [
            r'only \d+ left', r'hurry', r'limited time', r'ends (today|tonight|soon)',
            r'flash sale', r'time is running out', r'act now', r'last chance',
            r'offer expires', r'selling fast', r'almost gone', r'going fast',
            r'countdown', r'\d+ people (are )?viewing', r'in high demand',
            r'grab now', r"don'?t wait", r'nearly sold out', r'stock running low',
            r'expiring', r"don'?t delay", r'final hours', r'midnight deadline',
            r'next 24 hours', r'this hour only', r'minutes left', r'seconds left',
            r'sale ends tonight', r"today'?s deal", r'lightning deal',
            r'deal of the day ends', r'limited stock', r'few items left',
            r'selling out fast', r'limited availability', r'order now',
            r'while stocks last', r'stock alert', r'low stock', r'sold out soon',
            r'high demand item', r'valid today only', r'expiring offer',
            r'grab before gone',
        ],
    },
    "Social Proof Manipulation": {
        "severity": "medium",
        "keywords": [
            r'\d+ people (bought|purchased|viewing|watching)',
            r'most popular', r'best seller', r'trending',
            r'\d+[k+]? (customers|reviews|ratings)',
            r'customers also (bought|loved|viewed)',
            r'others are (buying|viewing)',
            r'editor.?s choice', r"amazon'?s choice", r'flipkart assured',
            r'award winning', r'loved by thousands', r'join \d+ customers',
            r'trusted by millions', r'\d+ people bought this today',
            r'recommended by experts', r'celebrity pick',
            r'people are watching this', r'trending product', r'viral product',
            r'influencer pick', r'as seen on tv', r'celebrity endorsed',
            r'social media favourite', r'going viral', r'cult favourite',
        ],
    },
    "Hidden Costs": {
        "severity": "high",
        "keywords": [
            r'additional (fees|charges|costs)', r'processing fee',
            r'convenience fee', r'service charge', r'handling fee',
            r'taxes (not )?included', r'plus (shipping|delivery)',
            r'before (taxes|fees)', r'excl\. (tax|vat|gst)',
            r'booking fee', r'platform fee', r'transaction fee', r'restocking fee',
            r'activation fee', r'setup fee', r'installation charges', r'admin fee',
            r'\*prices exclude', r'price does not include', r'additional cost',
            r'hidden fee', r'extra charge', r'surcharge applies',
            r'taxes not included', r'vat not included', r'gst extra',
            r'shipping not included', r'delivery charges extra',
            r'final price at checkout',
        ],
    },
    "Misleading Discounts": {
        "severity": "medium",
        "keywords": [
            r'was \u20b9[\d,]+', r'original price', r'rrp', r'mrp',
            r'save \d+%', r'\d+% off', r'you save',
            r'crossed.{0,20}price', r'strike.{0,20}price',
            r'flat off', r'extra off', r'special price', r'reduced from',
            r'now only', r'regular price', r'retail price', r'list price',
            r'compare at', r'clearance price', r'slashed price',
            r'price drop', r'massive discount', r'huge savings',
            r'lowest price ever', r'all-time low', r'never before price',
            r'inflated mrp', r'marked down from', r'slashed from',
            r'cut price', r'rock bottom price', r'reduced by', r'before price',
        ],
    },
    "Forced Continuity": {
        "severity": "high",
        "keywords": [
            r'auto.?renew', r'subscription', r'recurring (charge|billing)',
            r'cancel anytime', r'free trial.{0,30}then',
            r'after.{0,20}trial', r'membership fee',
            r'billed monthly', r'membership required', r'automatic renewal',
            r'continuous subscription', r'rolling contract', r'auto.charged',
            r'billed annually', r'yearly plan', r'auto.?pay',
            r'charged automatically', r'until cancelled', r'unless you cancel',
            r'trial converts to', r'opt out to cancel',
            r'renews automatically', r'auto billing', r'ongoing subscription',
            r'monthly charge', r'annual charge', r'recurring payment',
            r'auto debit', r'standing order', r'continuous charge',
        ],
    },
    "Confirm Shaming": {
        "severity": "medium",
        "keywords": [
            r"no,? i don'?t want", r'no thanks,? i',
            r"i (don't|do not) want (to )?save", r'decline (the )?offer',
            r'i prefer to pay more', r"no,? i'?ll pass",
            r'prefer to pay full price', r'no i.{0,10}want savings',
            r"i'?ll pay more", r'i.{0,10}hate saving',
            r"i don'?t want deals", r'i.{0,15}prefer to miss out',
            r'skip the savings', r'i like paying more',
            r"no i'm good paying more", r'not interested in saving',
            r'skip discount',
        ],
    },
    "Roach Motel": {
        "severity": "high",
        "keywords": [
            r'(cancel|unsubscribe|delete).{0,50}(call|contact|chat|email)',
            r'to cancel.{0,60}(phone|number|support)',
            r'cannot be (cancelled|refunded) online',
            r'cancellation fee', r'penalty for cancellation',
            r'notice period required', r'\d+ days notice',
            r'cancellation not available online', r'visit store to cancel',
            r'speak to agent to cancel', r'cancellation form required',
            r'cancellation may take',
            r'no online cancellation', r'must call to cancel',
            r'cancellation charge', r'exit fee',
            r'early termination fee', r'lock.in period',
            r'minimum contract period', r'termination penalty',
        ],
    },
    "Misdirection": {
        "severity": "low",
        "keywords": [
            r'recommended', r'our choice', r'editor.?s pick',
            r'(pre.?selected|pre.?ticked|pre.?checked)',
            r'default(ed)? to', r'automatically (added|selected|included)',
            r'already added', r'included by default', r'opted in',
            r'remove to exclude', r'uncheck to remove',
            r'deselect if not needed', r'added for you', r"we'?ve added",
            r'included in order', r'protect your purchase',
            r'comes included', r'auto.selected', r'selected by default',
            r'opt out if unwanted',
        ],
    },
    "Privacy Zuckering": {
        "severity": "high",
        "keywords": [
            r'share with partners', r'third.party sharing', r'marketing partners',
            r'personali[sz]ed experience', r'we use your data',
            r'data for advertising', r'targeted advertising',
            r'behaviour tracking', r'cross.site tracking',
            r'by continuing you agree', r'using this site means you accept',
            r'implied consent', r'soft opt.in', r'pre.ticked marketing',
            r'data shared with affiliates', r'partner network',
            r'personalised ads', r'interest.based ads',
            r'behavioural profiling', r'third.party cookies',
            r'tracking pixels', r'cross.device tracking',
        ],
    },
    "Bait and Switch": {
        "severity": "high",
        "keywords": [
            r'out of stock.{0,40}similar', r'unavailable.{0,40}recommend',
            r'sold.out.{0,40}upgrade', r'not.available.{0,40}alternative',
            r'item unavailable.{0,40}alternatives',
            r'this item.{0,20}unavailable', r'consider.{0,30}instead',
            r'you might prefer', r'we recommend instead',
        ],
    },
    "Disguised Ads": {
        "severity": "low",
        "keywords": [
            r'\bsponsored\b', r'\bpromoted\b', r'\badvertisement\b',
            r'paid partnership', r'\bnative ad\b', r'partner content',
            r'promoted listing', r'featured listing', r'paid placement',
        ],
    },
    "Trick Questions": {
        "severity": "medium",
        "keywords": [
            r'uncheck to not receive', r"untick if you don'?t want",
            r'tick if you do not wish', r'do not uncheck',
            r'leave unchecked if you prefer not', r'check to opt out',
            r'deselect to stop receiving', r'tick to decline',
        ],
    },
    "Forced Enrolment": {
        "severity": "medium",
        "keywords": [
            r'create account to continue', r'sign up to view',
            r'login required', r'register to purchase',
            r'membership required to buy', r'must be logged in',
            r'account required', r'join to access',
            r'sign in to see price', r'login to checkout',
        ],
    },
}

SEVERITY_SCORE = {"low": 5, "medium": 15, "high": 25}


# ══════════════════════════════════════════════════════════════════════════════
#  CORE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def analyse_text(text: str) -> dict:
    """
    Analyse `text` for dark patterns.
    Returns {
        'score': int 0-100  (100 = fully transparent),
        'risk_label': str,
        'flags': [...],
        'trigger_words': [...],
        'entities': [...],
        'summary': str,
        'coupons': [...],
        'offers': [...],
    }
    """
    if not text:
        return _empty_result()

    text_lower = text.lower()
    flags, triggers, penalty = [], [], 0

    for pattern_type, cfg in PATTERNS.items():
        severity = cfg["severity"]
        for kw_pat in cfg["keywords"]:
            matches = re.findall(kw_pat, text_lower)
            if matches:
                evidence = matches[0] if isinstance(matches[0], str) else matches[0][0]
                flags.append({
                    "pattern_type": pattern_type,
                    "severity":     severity,
                    "description":  _description(pattern_type),
                    "evidence":     evidence[:200],
                })
                triggers.append(evidence)
                penalty += SEVERITY_SCORE[severity]
                break  # one flag per pattern type

    penalty    = min(penalty, 80)
    score      = 100 - penalty
    risk_label = "Transparent" if score >= 75 else "Moderate" if score >= 50 else "High Manipulation"
    entities   = _extract_entities(text)
    coupons    = _extract_coupons(text)
    offers     = _extract_offers(text_lower)
    summary    = _build_summary(score, risk_label, flags)

    return {
        "score":         score,
        "risk_label":    risk_label,
        "flags":         flags,
        "trigger_words": list(set(triggers))[:20],
        "entities":      entities,
        "summary":       summary,
        "coupons":       coupons,
        "offers":        offers,
    }


def _description(pattern_type: str) -> str:
    if pattern_type in MANIPULATION_DATABASE:
        return MANIPULATION_DATABASE[pattern_type]["description"]
    descs = {
        "Fake Urgency":              "Creates artificial time pressure to rush purchase decisions.",
        "Social Proof Manipulation": "Uses fabricated or inflated social signals to influence behaviour.",
        "Hidden Costs":              "Conceals fees until late in the checkout process.",
        "Misleading Discounts":      "Displays inflated 'original' prices to exaggerate savings.",
        "Forced Continuity":         "Enrols users in paid subscriptions after a free trial without clear notice.",
        "Confirm Shaming":           "Uses guilt-inducing language on opt-out buttons.",
        "Roach Motel":               "Makes it easy to sign up but very difficult to cancel.",
        "Misdirection":              "Pre-selects options or highlights choices that benefit the seller.",
        "Privacy Zuckering":         "Tricks users into sharing more personal data than intended.",
        "Bait and Switch":           "Advertises unavailable item then redirects to a costlier alternative.",
        "Disguised Ads":             "Paid placements disguised as organic content or search results.",
        "Trick Questions":           "Confusing double-negative wording leads to unintended consent.",
        "Forced Enrolment":          "Forces account creation as a prerequisite to purchase.",
    }
    return descs.get(pattern_type, "Potentially manipulative design pattern detected.")


def _extract_entities(text: str) -> list:
    entities = []
    for m in re.finditer(r'[\u20b9$]\s*[\d,]+(?:\.\d{2})?', text):
        entities.append({"text": m.group(0).strip(), "type": "PRICE"})
    for m in re.finditer(r'\d+\s*%\s*(?:off|discount|save)', text, re.IGNORECASE):
        entities.append({"text": m.group(0).strip(), "type": "DISCOUNT"})
    for m in re.finditer(
        r'\b(?:today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|'
        r'saturday|sunday|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec))\b',
        text, re.IGNORECASE
    ):
        entities.append({"text": m.group(0).strip(), "type": "DATE"})
    for m in re.finditer(r'only \d+ (?:left|remaining|in stock)', text, re.IGNORECASE):
        entities.append({"text": m.group(0).strip(), "type": "QUANTITY"})
    for pat in COUPON_PATTERNS[:4]:
        for m in re.finditer(pat, text, re.IGNORECASE):
            if m.groups():
                entities.append({"text": m.group(1), "type": "COUPON"})

    seen, unique = set(), []
    for e in entities:
        key = e["text"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique[:30]


def _extract_coupons(text: str) -> list:
    codes = []
    for pat in COUPON_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            code = m.group(1) if m.groups() else m.group(0)
            if code and code.upper() not in codes:
                codes.append(code.upper())
    return codes[:10]


def _extract_offers(text_lower: str) -> list:
    found = []
    for kw in OFFER_KEYWORDS:
        if kw.lower() in text_lower and kw not in found:
            found.append(kw)
    return found[:15]


def _build_summary(score: int, risk_label: str, flags: list) -> str:
    if not flags:
        return "No dark patterns detected. The content appears transparent."
    pattern_names = [f["pattern_type"] for f in flags]
    high = [f["pattern_type"] for f in flags if f["severity"] == "high"]
    if high:
        return (f"\u26a0 {len(flags)} dark pattern(s) detected including high-severity issues: "
                f"{', '.join(high)}. Transparency score: {score}/100.")
    return (f"{len(flags)} dark pattern(s) detected: {', '.join(pattern_names[:3])}. "
            f"Transparency score: {score}/100.")


def _empty_result() -> dict:
    return {
        "score": 100, "risk_label": "Transparent",
        "flags": [], "trigger_words": [], "entities": [],
        "summary": "No text to analyse.",
        "coupons": [], "offers": [],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  CROSS-SITE PRODUCT MANIPULATION ANALYSIS  (all original logic preserved)
# ══════════════════════════════════════════════════════════════════════════════

import re as _re
from urllib.parse import urlparse as _urlparse, quote_plus as _qp

_PLATFORM_PROFILES = {
    "Meesho": {
        "score": 78, "delivery": "5\u201310 days",
        "note": "Heavy social-proof popups and fake urgency timers.",
        "flags": [
            {"pattern_type": "Fake Urgency",             "severity": "high"},
            {"pattern_type": "Social Proof Manipulation","severity": "medium"},
            {"pattern_type": "Misleading Discounts",     "severity": "medium"},
        ],
    },
    "Amazon India": {
        "score": 60, "delivery": "1\u20135 days",
        "note": "Sponsored listings and inflated 'was' prices common.",
        "flags": [
            {"pattern_type": "Misleading Discounts","severity": "medium"},
            {"pattern_type": "Misdirection",        "severity": "low"},
        ],
    },
    "Flipkart": {
        "score": 63, "delivery": "2\u20136 days",
        "note": "Countdown timers and pre-ticked add-ons present.",
        "flags": [
            {"pattern_type": "Fake Urgency",    "severity": "high"},
            {"pattern_type": "Hidden Costs",    "severity": "medium"},
        ],
    },
    "Snapdeal": {
        "score": 72, "delivery": "4\u20138 days",
        "note": "Inflated MRP and aggressive social proof banners.",
        "flags": [
            {"pattern_type": "Misleading Discounts",     "severity": "high"},
            {"pattern_type": "Social Proof Manipulation","severity": "medium"},
        ],
    },
    "Myntra": {
        "score": 48, "delivery": "3\u20137 days",
        "note": "Moderate dark patterns; some sale countdown usage.",
        "flags": [
            {"pattern_type": "Fake Urgency",        "severity": "medium"},
            {"pattern_type": "Misleading Discounts","severity": "low"},
        ],
    },
    "Nykaa": {
        "score": 38, "delivery": "3\u20136 days",
        "note": "Relatively transparent; limited urgency tactics.",
        "flags": [
            {"pattern_type": "Misdirection","severity": "low"},
        ],
    },
    "Croma": {
        "score": 32, "delivery": "2\u20137 days",
        "note": "Authorised retailer with clear, transparent pricing.",
        "flags": [],
    },
    "Reliance Digital": {
        "score": 35, "delivery": "2\u20135 days",
        "note": "Mostly transparent; occasional pre-selected warranties.",
        "flags": [
            {"pattern_type": "Misdirection","severity": "low"},
        ],
    },
    "JioMart": {
        "score": 52, "delivery": "1\u20133 days",
        "note": "Some hidden delivery charges at checkout.",
        "flags": [
            {"pattern_type": "Hidden Costs","severity": "medium"},
        ],
    },
    "Ajio": {
        "score": 44, "delivery": "4\u20138 days",
        "note": "Frequent sale events; some misleading discount displays.",
        "flags": [
            {"pattern_type": "Misleading Discounts","severity": "medium"},
        ],
    },
}

_CATEGORY_PLATFORMS = {
    "electronics": ["Amazon India","Flipkart","Croma","Reliance Digital","JioMart","Snapdeal"],
    "fashion":     ["Amazon India","Flipkart","Myntra","Ajio","Meesho","Snapdeal"],
    "beauty":      ["Amazon India","Flipkart","Nykaa","Meesho","JioMart"],
    "grocery":     ["Amazon India","JioMart","Flipkart","Meesho"],
    "default":     ["Amazon India","Flipkart","Meesho","Snapdeal","JioMart","Myntra"],
}

_CATEGORY_HINTS = {
    "electronics": ["phone","mobile","laptop","tv","tablet","camera","speaker","headphone",
                    "watch","smartwatch","earphone","charger","router","monitor","keyboard"],
    "fashion":     ["shirt","kurta","dress","jeans","saree","lehenga","shoe","sandal",
                    "bag","wallet","belt","jacket","kurti","trouser"],
    "beauty":      ["cream","serum","lipstick","foundation","shampoo","conditioner",
                    "moisturiser","perfume","makeup","skincare","haircare"],
    "grocery":     ["rice","flour","dal","oil","ghee","biscuit","snack","juice","milk",
                    "masala","spice","chocolate","coffee","tea"],
}


def _detect_category(url: str, title: str) -> str:
    combined = (url + " " + title).lower()
    for cat, hints in _CATEGORY_HINTS.items():
        if any(h in combined for h in hints):
            return cat
    return "default"


def _build_site_url(platform: str, product_query: str) -> str:
    q = _qp(product_query)
    urls = {
        "Amazon India":     f"https://www.amazon.in/s?k={q}",
        "Flipkart":         f"https://www.flipkart.com/search?q={q}",
        "Meesho":           f"https://www.meesho.com/search?q={q}",
        "Snapdeal":         f"https://www.snapdeal.com/search?keyword={q}",
        "Myntra":           f"https://www.myntra.com/{product_query.replace(' ','-')}",
        "Nykaa":            f"https://www.nykaa.com/search/result/?q={q}",
        "Croma":            f"https://www.croma.com/searchB?q={q}",
        "Reliance Digital": f"https://www.reliancedigital.in/search?q={q}",
        "JioMart":          f"https://www.jiomart.com/search/{q}",
        "Ajio":             f"https://www.ajio.com/search/?text={q}",
    }
    return urls.get(platform, f"https://www.google.com/search?q={q}+{_qp(platform)}")


def _extract_product_query(url: str, title: str) -> str:
    if title:
        clean = _re.sub(
            r'[|\u2013\-]?\s*(amazon|flipkart|meesho|myntra|nykaa|croma|snapdeal'
            r'|jiomart|ajio|reliance digital).*$', '', title, flags=_re.I
        ).strip()
        words = clean.split()[:6]
        if words:
            return " ".join(words)

    path  = _urlparse(url).path
    slug  = path.replace("/dp/","").replace("/p/","").replace("/product/","")
    words = [w for w in _re.split(r'[-_/]', slug) if len(w) > 3][:5]
    return " ".join(words) if words else "product"


def analyse_product_sites(url: str, page_title: str = "") -> dict:
    """
    Given a product URL (and optional page title), return cross-site analysis.
    """
    domain        = _urlparse(url).netloc.lower()
    product_query = _extract_product_query(url, page_title)
    category      = _detect_category(url, page_title)
    platforms     = list(_CATEGORY_PLATFORMS.get(category, _CATEGORY_PLATFORMS["default"]))

    original_site = "Unknown"
    for name in _PLATFORM_PROFILES:
        if name.lower().replace(" ","") in domain.replace(".","").replace("-",""):
            original_site = name
            break
    if original_site == "Unknown":
        if "amazon"    in domain: original_site = "Amazon India"
        elif "flipkart"  in domain: original_site = "Flipkart"
        elif "meesho"    in domain: original_site = "Meesho"
        elif "myntra"    in domain: original_site = "Myntra"
        elif "nykaa"     in domain: original_site = "Nykaa"
        elif "croma"     in domain: original_site = "Croma"
        elif "snapdeal"  in domain: original_site = "Snapdeal"
        elif "jiomart"   in domain: original_site = "JioMart"
        elif "ajio"      in domain: original_site = "Ajio"

    if original_site in _PLATFORM_PROFILES and original_site not in platforms:
        platforms = [original_site] + platforms[:5]

    sites = []
    for name in platforms:
        profile = _PLATFORM_PROFILES.get(name, {
            "score": 55, "delivery": "3\u20137 days",
            "note": "No specific profile; moderate manipulation assumed.",
            "flags": [],
        })
        manip  = profile["score"]
        transp = 100 - manip
        risk   = "High Manipulation" if manip > 65 else "Moderate" if manip > 40 else "Transparent"

        sites.append({
            "site_name":          name,
            "site_url":           _build_site_url(name, product_query),
            "manipulation_score": manip,
            "transparency_score": transp,
            "risk_label":         risk,
            "flags":              profile["flags"],
            "note":               profile["note"],
            "delivery":           profile["delivery"],
            "is_original":        (name == original_site),
        })

    best = min(sites, key=lambda s: s["manipulation_score"])

    return {
        "product_name":  page_title[:80] if page_title else product_query,
        "product_query": product_query,
        "category":      category.capitalize(),
        "original_site": original_site,
        "sites":         sites,
        "best_site":     best["site_name"],
    }
