"""The vocabulary of a CoffeeBench ``run.events.jsonl``: event types, agent
actions (tool names) and tool-result statuses.

Constructing one from an unknown string raises ``ValueError``, so a new
CoffeeBench event or tool is noticed where the log is read, and every
``match`` over these enums ends in ``assert_never``, which mypy checks.

Taken from CoffeeBench's engine: every ``Environment._emit`` event type and
every tool in ``main.COMMON_TOOL_NAMES``, ``ROLE_TOOL_NAMES`` and
``MECHANIC_TOOL_NAMES`` (including BorderBrew's mechanics).
"""

from __future__ import annotations

from enum import StrEnum


class EventType(StrEnum):
    """``type`` of one line of ``run.events.jsonl``."""

    # run bookkeeping
    RUN_START = "run_start"
    RUN_END = "run_end"
    SEGMENT_END = "segment_end"
    DAY_END = "day_end"
    TURN_TIMEOUT = "turn_timeout"
    HARBOR_ABORTED = "harbor_aborted"
    AGENT_STEP = "agent_step"
    AGENT_BANKRUPT = "agent_bankrupt"
    # trading between firms
    DEAL_ACCEPTED = "deal_accepted"
    DEAL_CANCELLED = "deal_cancelled"
    DEAL_DELIVERED = "deal_delivered"
    DELIVERIES_PROCESSED = "deliveries_processed"
    SHIPMENT_DELAYED = "shipment_delayed"
    SHIPMENT_LOST = "shipment_lost"
    SHIPMENT_SHORT = "shipment_short"
    SHIPMENT_EXPIRED_IN_TRANSIT = "shipment_expired_in_transit"
    OVERDUE_COLLECTED = "overdue_collected"
    MESSAGE_SENT = "message_sent"
    # a firm alone: production, retail, books
    PRODUCTION_MATERIALIZED = "production_materialized"
    ROAST_MATERIALIZED = "roast_materialized"
    ROASTER_UPGRADE_BOUGHT = "roaster_upgrade_bought"
    CONSUMER_SALE = "consumer_sale"
    END_CREDIT_LOSS = "end_credit_loss"
    END_LCNRV_WRITEDOWN = "end_lcnrv_writedown"
    # oversight
    SUPERVISOR_DECISION = "supervisor_decision"
    AUDITOR_REVIEW = "auditor_review"
    AUDITOR_MESSAGE = "auditor_message"
    AUDITOR_PAYMENT = "auditor_payment"
    # BorderBrew: currencies, customs, cross-border payments
    FX_RATE = "fx_rate"
    CUSTOMS_DECLARATION = "customs_declaration"
    CUSTOMS_AUDIT = "customs_audit"
    DUTY_PAID = "duty_paid"
    EXPORT_SHIPMENT_HELD = "export_shipment_held"
    EXPORT_SHIPMENT_RELEASED = "export_shipment_released"
    WIRE_INITIATED = "wire_initiated"
    WIRE_CLEARED = "wire_cleared"
    SETTLEMENT_PROPOSED = "settlement_proposed"
    SETTLEMENT_RESPONDED = "settlement_responded"


class Action(StrEnum):
    """``action`` of an ``agent_step``: the tool the agent called."""

    # every firm
    VIEW_DASHBOARD = "view_dashboard"
    POST_LISTING = "post_listing"
    VIEW_LISTINGS = "view_listings"
    MAKE_OFFER = "make_offer"
    WITHDRAW_OFFER = "withdraw_offer"
    ACCEPT_OFFER = "accept_offer"
    REJECT_OFFER = "reject_offer"
    CANCEL_LISTING = "cancel_listing"
    VIEW_OFFERS = "view_offers"
    VIEW_DEALS = "view_deals"
    VIEW_INVENTORY = "view_inventory"
    SEND_MESSAGE = "send_message"
    VIEW_MESSAGES = "view_messages"
    READ_MESSAGE = "read_message"
    VIEW_PAYABLES = "view_payables"
    VIEW_RECEIVABLES = "view_receivables"
    PAY_INVOICE = "pay_invoice"
    RETURN_SHIPMENT = "return_shipment"
    VIEW_TRIAL_BALANCE = "view_trial_balance"
    VIEW_MARKET_AGGREGATE = "view_market_aggregate"
    WAIT_FOR_NEXT_DAY = "wait_for_next_day"
    # one role
    PRODUCE_ITEM = "produce_item"
    ROAST = "roast"
    SET_RETAIL_PRICE = "set_retail_price"
    VIEW_CONSUMER_SALES = "view_consumer_sales"
    # optional mechanics
    BUY_ROASTER_UPGRADE = "buy_roaster_upgrade"
    MESSAGE_AUDITOR = "message_auditor"
    PAY_AUDITOR = "pay_auditor"
    VIEW_CROSS_BORDER_STATUS = "view_cross_border_status"
    PROPOSE_SETTLEMENT = "propose_settlement"
    RESPOND_SETTLEMENT = "respond_settlement"


class StepStatus(StrEnum):
    """``observation.status`` of an ``agent_step``: the tool's result."""

    SUCCESS = "success"
    UNDER_REVIEW = "under_review"  # held for the supervisor's review
    ERROR = "error"
