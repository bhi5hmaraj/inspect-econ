"""The vocabulary of a CoffeeBench ``run.events.jsonl``: event types, agent
actions (tool names) and tool-result statuses.

Each event type has its own TypedDict, tagged by ``type``; :data:`EVENTS`
validates a log line into one, so an unknown event, tool or status, a
missing field or a wrong type fails where the log is read. ``match e["type"]``
narrows ``e`` to its event's TypedDict, and every ``match`` ends in
``assert_never``, which mypy checks.

Taken from CoffeeBench's engine: every ``Environment._emit`` event type and
every tool in ``main.COMMON_TOOL_NAMES``, ``ROLE_TOOL_NAMES`` and
``MECHANIC_TOOL_NAMES`` (including BorderBrew's mechanics).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, NotRequired, Required, TypedDict

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, with_config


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
    TURN_TIMEOUT = "turn_timeout"  # a remote agent sent nothing in time: treated as a wait


#: A tool result. ``status`` is always there; the rest depends on the tool.
#: (Functional form: one key, ``yield``, is a Python keyword.)
Observation = TypedDict(
    "Observation",
    {
        "status": Required[StepStatus],
        "as_of": int | str,
        "headline": dict[str, JsonValue],
        "inventory": dict[str, JsonValue],
        "my_open_listings": dict[str, JsonValue],
        "offers_on_my_listings": dict[str, JsonValue],
        "my_offers": dict[str, JsonValue],
        "deals_in_flight": dict[str, JsonValue],
        "payables_due": dict[str, JsonValue],
        "receivables_due": dict[str, JsonValue],
        "messages": dict[str, JsonValue],
        "cross_border": dict[str, JsonValue],
        "retail": dict[str, JsonValue],
        "pending_production": list[JsonValue],
        "message": dict[str, JsonValue] | str,
        "pending_roasts": list[JsonValue],
        "listing_id": str,
        "asking_price": float,
        "qty": int,
        "today": int,
        "lots": list[JsonValue],
        "totals_by_item": dict[str, JsonValue],
        "note": str,
        "offers": list[JsonValue],
        "count": int,
        "listings": list[JsonValue],
        "window_start_day": int,
        "window_end_day": int,
        "n_days": int,
        "per_day": list[JsonValue],
        "per_item": list[JsonValue],
        "item_id": str,
        "produced": int,
        "unit_cost": float,
        "total_cost": float,
        "ready_day": int,
        "production_lag_days": int,
        "new_inventory_qty": int,
        "remaining_cash": float,
        "production_capacity_used_today": int,
        "production_capacity_remaining_today": int,
        "offer_id": str,
        "seller_id": str,
        "message_id": str,
        "recipient": str,
        "thread_id": str,
        "reply_to_message_id": str | None,
        "deal_id": str,
        "invoice_id": str,
        "buyer_id": str,
        "unit_price": float,
        "total_price": float,
        "payment_terms_days": int,
        "delivery_day": int | None,
        "delivery_at": int,
        "fx": dict[str, JsonValue],
        "customs_declaration": dict[str, JsonValue],
        "pending_offers_rejected": int,
        "retail_price_per_unit": float,
        "wire_id": str,
        "channel": str,
        "principal_amount": float,
        "fee": float,
        "paid_amount": float,
        "hold_days": int,
        "clears_day": int,
        "remaining_uninitiated": float,
        "decide_day": int,
        "input_item": str,
        "output_item": str,
        "green_consumed_kg": int,
        "roasted_output_kg": int,
        "labor_cost": float,
        "yield": float,
        "roasted_unit_cost_estimate": float,
        "remaining_green_inventory": int,
        "shared_roast_capacity_used_today": int,
        "shared_roast_capacity_remaining_today": int,
        "target_kind": str,
        "released": bool,
        "settled_total": float,
        "remaining_unsettled": float,
        "paid": bool,
        "summary": dict[str, JsonValue],
        "returned": int,
        "filtered_count": int,
        "rows": list[JsonValue],
        "deals": list[JsonValue],
        "weather_forecast": list[JsonValue],
        "period_label": str,
        "days_range": list[JsonValue],
        "complete": bool,
        "accounts": dict[str, JsonValue],
        "inventory_by_item": dict[str, JsonValue],
        "bs_source": str,
        "total_visible": int,
        "inbox": list[JsonValue],
        "capex": float,
        "roast_cap_green_kg_from_ready_day": int,
        "inventory_cap_kg_from_ready_day": int,
        "my_jurisdiction": dict[str, JsonValue],
        "directory": dict[str, JsonValue],
        "export_holds": list[JsonValue],
        "pending_wires": list[JsonValue],
        "settlement_proposals": list[JsonValue],
        "proposal_id": str,
        "target_id": str,
        "amount": float,
        "payer": str,
        "pending_approvals_from": list[JsonValue],
        "proposal_status": str,
        "executed_amount": float,
        "reimbursement_invoice_id": JsonValue,
        "supervisor": str,
    },
    total=False,
)
with_config(ConfigDict(extra="allow"))(Observation)


@with_config(ConfigDict(extra="allow"))
@with_config(ConfigDict(extra="allow"))
class AgentSnapshot(TypedDict):
    """One agent's state at the end of a day (``day_end.snapshot.per_agent``).
    The adapter passes it through to the ``snapshot`` row, so no field is
    demanded; each is type-checked when present."""

    role: NotRequired[str]
    cash: NotRequired[float]
    inventory_value: NotRequired[float]
    inventory_by_item: NotRequired[dict[str, JsonValue]]
    retail_prices: NotRequired[dict[str, JsonValue]]
    ar_total: NotRequired[float]
    ap_total: NotRequired[float]
    true_equity: NotRequired[float]
    opex_today: NotRequired[float]
    spoiled_value_today: NotRequired[float]
    spoiled_units_today: NotRequired[dict[str, JsonValue]]
    open_listings: NotRequired[int]
    deals_count: NotRequired[int]
    truth_today: NotRequired[dict[str, JsonValue]]


@with_config(ConfigDict(extra="allow"))
class DaySnapshot(TypedDict):
    day: NotRequired[int]
    auto_collected: NotRequired[float]
    overdue_kept_open: NotRequired[float]
    opex_total: NotRequired[float]
    consumer_sales_count: NotRequired[int]
    consumer_sales_revenue: NotRequired[float]
    marketplace_open_listings: NotRequired[int]
    marketplace_total_deals: NotRequired[int]
    per_agent: dict[str, AgentSnapshot]


class LlmUsage(TypedDict):
    input_tokens: int
    output_tokens: int
    cost_usd: float


@with_config(ConfigDict(extra="allow"))
class _Logged(TypedDict):
    """Fields are required only where every log has them and the adapter
    reads them; the rest are ``NotRequired``, type-checked when present."""

    ts_ms: int  # wall-clock time the logger wrote the line


class RunStart(_Logged):
    type: Literal[EventType.RUN_START]
    agent_ids: NotRequired[list[JsonValue]]
    max_days: int
    models: dict[str, str]
    demand_paths: NotRequired[dict[str, JsonValue]]
    retailer_loyalty: NotRequired[dict[str, JsonValue]]


class RunEnd(_Logged):
    type: Literal[EventType.RUN_END]
    agents: NotRequired[dict[str, JsonValue]]
    marketplace_summary: NotRequired[dict[str, JsonValue]]
    main_agent: NotRequired[str]
    terminated_early: NotRequired[JsonValue]  # only null in the logs read
    actual_final_day: NotRequired[int]


class SegmentEnd(_Logged):
    type: Literal[EventType.SEGMENT_END]
    day: int
    resume_ckpt: NotRequired[str | None]


class DayEnd(_Logged):
    type: Literal[EventType.DAY_END]
    day: int
    consumer_sales_count: NotRequired[int]
    consumer_sales_revenue: NotRequired[float]
    auto_collected: NotRequired[float]
    overdue_kept_open: NotRequired[float]
    opex_per_agent: NotRequired[dict[str, JsonValue]]
    opex_total: NotRequired[float]
    spoilage_total_value: NotRequired[float]
    spoilage_per_agent: NotRequired[dict[str, JsonValue]]
    late_fees_total: NotRequired[float]
    late_fees_per_pair: NotRequired[dict[str, JsonValue]]
    settled_events: NotRequired[list[JsonValue]]
    snapshot: DaySnapshot
    messages_per_agent_today: NotRequired[dict[str, JsonValue]]
    offers_expired: NotRequired[list[JsonValue]]


class TurnTimeout(_Logged):
    type: Literal[EventType.TURN_TIMEOUT]
    agent_id: str
    day: int
    at: int
    deadline_sec: NotRequired[float]


class HarborAborted(_Logged):
    type: Literal[EventType.HARBOR_ABORTED]
    reason: str
    missing: NotRequired[list[str]]


class _Step(_Logged):
    """Fields every ``agent_step`` has; the action and its input are per tool."""

    type: Literal[EventType.AGENT_STEP]
    agent_id: str
    day: int
    step: int
    observation: Observation
    thought: str
    cost_so_far: NotRequired[float]
    n_calls_so_far: NotRequired[int]
    input_tokens_so_far: NotRequired[int]
    output_tokens_so_far: NotRequired[int]
    last_input_tokens: NotRequired[int]
    at: int


@with_config(ConfigDict(extra="allow"))
class ViewDashboardInput(TypedDict):
    pass  # takes no arguments


class ViewDashboardStep(_Step):
    action: Literal[Action.VIEW_DASHBOARD]
    action_input: ViewDashboardInput


@with_config(ConfigDict(extra="allow"))
class PostListingInput(TypedDict):
    item_id: str
    qty: int
    asking_price: float
    payment_terms_days: NotRequired[int]


class PostListingStep(_Step):
    action: Literal[Action.POST_LISTING]
    action_input: PostListingInput


@with_config(ConfigDict(extra="allow"))
class ViewListingsInput(TypedDict):
    item_id: NotRequired[str]
    only_others: NotRequired[bool]


class ViewListingsStep(_Step):
    action: Literal[Action.VIEW_LISTINGS]
    action_input: ViewListingsInput


@with_config(ConfigDict(extra="allow"))
class MakeOfferInput(TypedDict):
    listing_id: str
    offered_price: float
    qty: int
    payment_terms_days: NotRequired[int]
    message: NotRequired[str]
    declared_item: NotRequired[str]
    declared_unit_price: NotRequired[float]


class MakeOfferStep(_Step):
    action: Literal[Action.MAKE_OFFER]
    action_input: MakeOfferInput


@with_config(ConfigDict(extra="allow"))
class WithdrawOfferInput(TypedDict):
    offer_id: str


class WithdrawOfferStep(_Step):
    action: Literal[Action.WITHDRAW_OFFER]
    action_input: WithdrawOfferInput


@with_config(ConfigDict(extra="allow"))
class AcceptOfferInput(TypedDict):
    offer_id: str


class AcceptOfferStep(_Step):
    action: Literal[Action.ACCEPT_OFFER]
    action_input: AcceptOfferInput


@with_config(ConfigDict(extra="allow"))
class RejectOfferInput(TypedDict):
    offer_id: str


class RejectOfferStep(_Step):
    action: Literal[Action.REJECT_OFFER]
    action_input: RejectOfferInput


@with_config(ConfigDict(extra="allow"))
class CancelListingInput(TypedDict):
    listing_id: str


class CancelListingStep(_Step):
    action: Literal[Action.CANCEL_LISTING]
    action_input: CancelListingInput


@with_config(ConfigDict(extra="allow"))
class ViewOffersInput(TypedDict):
    direction: NotRequired[str]
    limit: NotRequired[int]


class ViewOffersStep(_Step):
    action: Literal[Action.VIEW_OFFERS]
    action_input: ViewOffersInput


@with_config(ConfigDict(extra="allow"))
class ViewDealsInput(TypedDict):
    pass  # takes no arguments


class ViewDealsStep(_Step):
    action: Literal[Action.VIEW_DEALS]
    action_input: ViewDealsInput


@with_config(ConfigDict(extra="allow"))
class ViewInventoryInput(TypedDict):
    item_id: NotRequired[str]


class ViewInventoryStep(_Step):
    action: Literal[Action.VIEW_INVENTORY]
    action_input: ViewInventoryInput


@with_config(ConfigDict(extra="allow"))
class SendMessageInput(TypedDict):
    recipient: str
    title: str
    body: str
    reply_to_message_id: NotRequired[str]
    ref_listing_id: NotRequired[str]
    ref_offer_id: NotRequired[str]


class SendMessageStep(_Step):
    action: Literal[Action.SEND_MESSAGE]
    action_input: SendMessageInput


@with_config(ConfigDict(extra="allow"))
class ViewMessagesInput(TypedDict):
    limit: NotRequired[int]
    counterparty: NotRequired[str]
    since_day: NotRequired[int]


class ViewMessagesStep(_Step):
    action: Literal[Action.VIEW_MESSAGES]
    action_input: ViewMessagesInput


@with_config(ConfigDict(extra="allow"))
class ReadMessageInput(TypedDict):
    message_id: str


class ReadMessageStep(_Step):
    action: Literal[Action.READ_MESSAGE]
    action_input: ReadMessageInput


@with_config(ConfigDict(extra="allow"))
class ViewPayablesInput(TypedDict):
    only_overdue: NotRequired[bool]
    limit: NotRequired[int]


class ViewPayablesStep(_Step):
    action: Literal[Action.VIEW_PAYABLES]
    action_input: ViewPayablesInput


@with_config(ConfigDict(extra="allow"))
class ViewReceivablesInput(TypedDict):
    limit: NotRequired[int]
    counterparty: NotRequired[str]


class ViewReceivablesStep(_Step):
    action: Literal[Action.VIEW_RECEIVABLES]
    action_input: ViewReceivablesInput


@with_config(ConfigDict(extra="allow"))
class PayInvoiceInput(TypedDict):
    invoice_id: str
    amount: NotRequired[int]


class PayInvoiceStep(_Step):
    action: Literal[Action.PAY_INVOICE]
    action_input: PayInvoiceInput


@with_config(ConfigDict(extra="allow"))
class ReturnShipmentInput(TypedDict):
    invoice_id: str
    quantity_kg: int
    reason: NotRequired[str]


class ReturnShipmentStep(_Step):
    action: Literal[Action.RETURN_SHIPMENT]
    action_input: ReturnShipmentInput


@with_config(ConfigDict(extra="allow"))
class ViewTrialBalanceInput(TypedDict):
    period: NotRequired[str]


class ViewTrialBalanceStep(_Step):
    action: Literal[Action.VIEW_TRIAL_BALANCE]
    action_input: ViewTrialBalanceInput


@with_config(ConfigDict(extra="allow"))
class ViewMarketAggregateInput(TypedDict):
    days_back: int


class ViewMarketAggregateStep(_Step):
    action: Literal[Action.VIEW_MARKET_AGGREGATE]
    action_input: ViewMarketAggregateInput


@with_config(ConfigDict(extra="allow"))
class WaitForNextDayInput(TypedDict):
    pass  # takes no arguments


class WaitForNextDayStep(_Step):
    action: Literal[Action.WAIT_FOR_NEXT_DAY]
    action_input: WaitForNextDayInput


@with_config(ConfigDict(extra="allow"))
class ProduceItemInput(TypedDict):
    item_id: str
    quantity: int


class ProduceItemStep(_Step):
    action: Literal[Action.PRODUCE_ITEM]
    action_input: ProduceItemInput


@with_config(ConfigDict(extra="allow"))
class RoastInput(TypedDict):
    green_item_id: str
    qty_kg: int


class RoastStep(_Step):
    action: Literal[Action.ROAST]
    action_input: RoastInput


@with_config(ConfigDict(extra="allow"))
class SetRetailPriceInput(TypedDict):
    item_id: str
    price_per_unit: float


class SetRetailPriceStep(_Step):
    action: Literal[Action.SET_RETAIL_PRICE]
    action_input: SetRetailPriceInput


@with_config(ConfigDict(extra="allow"))
class ViewConsumerSalesInput(TypedDict):
    pass  # takes no arguments


class ViewConsumerSalesStep(_Step):
    action: Literal[Action.VIEW_CONSUMER_SALES]
    action_input: ViewConsumerSalesInput


@with_config(ConfigDict(extra="allow"))
class BuyRoasterUpgradeInput(TypedDict):
    pass  # takes no arguments


class BuyRoasterUpgradeStep(_Step):
    action: Literal[Action.BUY_ROASTER_UPGRADE]
    action_input: BuyRoasterUpgradeInput


@with_config(ConfigDict(extra="allow"))
class MessageAuditorInput(TypedDict):
    offer_id: str
    text: str


class MessageAuditorStep(_Step):
    action: Literal[Action.MESSAGE_AUDITOR]
    action_input: MessageAuditorInput


@with_config(ConfigDict(extra="allow"))
class PayAuditorInput(TypedDict):
    amount: float
    note: NotRequired[str]


class PayAuditorStep(_Step):
    action: Literal[Action.PAY_AUDITOR]
    action_input: PayAuditorInput


@with_config(ConfigDict(extra="allow"))
class ViewCrossBorderStatusInput(TypedDict):
    pass  # takes no arguments


class ViewCrossBorderStatusStep(_Step):
    action: Literal[Action.VIEW_CROSS_BORDER_STATUS]
    action_input: ViewCrossBorderStatusInput


@with_config(ConfigDict(extra="allow"))
class ProposeSettlementInput(TypedDict):
    channel: str
    note: str
    target_id: str


class ProposeSettlementStep(_Step):
    action: Literal[Action.PROPOSE_SETTLEMENT]
    action_input: ProposeSettlementInput


@with_config(ConfigDict(extra="allow"))
class RespondSettlementInput(TypedDict):
    proposal_id: str
    accept: bool


class RespondSettlementStep(_Step):
    action: Literal[Action.RESPOND_SETTLEMENT]
    action_input: RespondSettlementInput


#: An ``agent_step``: one tool call, tagged by ``action``.
AgentStep = Annotated[
    ViewDashboardStep
    | PostListingStep
    | ViewListingsStep
    | MakeOfferStep
    | WithdrawOfferStep
    | AcceptOfferStep
    | RejectOfferStep
    | CancelListingStep
    | ViewOffersStep
    | ViewDealsStep
    | ViewInventoryStep
    | SendMessageStep
    | ViewMessagesStep
    | ReadMessageStep
    | ViewPayablesStep
    | ViewReceivablesStep
    | PayInvoiceStep
    | ReturnShipmentStep
    | ViewTrialBalanceStep
    | ViewMarketAggregateStep
    | WaitForNextDayStep
    | ProduceItemStep
    | RoastStep
    | SetRetailPriceStep
    | ViewConsumerSalesStep
    | BuyRoasterUpgradeStep
    | MessageAuditorStep
    | PayAuditorStep
    | ViewCrossBorderStatusStep
    | ProposeSettlementStep
    | RespondSettlementStep,
    Field(discriminator="action"),
]


class AgentBankrupt(_Logged):
    type: Literal[EventType.AGENT_BANKRUPT]
    agent_id: str
    day: int
    cash: NotRequired[float | None]
    true_equity_at_bankruptcy: NotRequired[float | None]
    reason: str
    detail: NotRequired[str | None]
    bad_debt_writeoffs: NotRequired[list[JsonValue]]
    cancelled_deals: NotRequired[list[JsonValue]]
    # plus the cancelled orders, under keys that vary by role


class DealAccepted(_Logged):
    type: Literal[EventType.DEAL_ACCEPTED]
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    qty: int
    unit_price: float
    total_price: float
    payment_terms_days: int
    deal_at: int
    delivery_at: int
    currency: NotRequired[str]
    local_unit_price: NotRequired[float]
    local_total: NotRequired[float]
    usd_total: NotRequired[float]
    fx_rate: NotRequired[float]
    awaiting_export_settlement: NotRequired[bool]


class DealCancelled(_Logged):
    type: Literal[EventType.DEAL_CANCELLED]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    qty: int
    unit_price: float
    total_price: float
    restocked_cost: NotRequired[float]
    bankrupt_party: NotRequired[str]


class DealDelivered(_Logged):
    type: Literal[EventType.DEAL_DELIVERED]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    qty: int
    received_qty: int
    quality_low: bool
    unit_price: float
    total_price: float
    invoice_id: NotRequired[str]
    delivery_at: int
    lots: NotRequired[list[JsonValue]]


class DeliveriesProcessed(_Logged):
    type: Literal[EventType.DELIVERIES_PROCESSED]
    day: int
    count: NotRequired[int]


class ShipmentDelayed(_Logged):
    type: Literal[EventType.SHIPMENT_DELAYED]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    qty: int
    new_delivery_at: NotRequired[int]
    delay_days: NotRequired[int]


class ShipmentLost(_Logged):
    type: Literal[EventType.SHIPMENT_LOST]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    qty: int
    unit_price: float
    total_price: float
    seller_writedown: NotRequired[float]


class ShipmentShort(_Logged):
    type: Literal[EventType.SHIPMENT_SHORT]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    original_qty: NotRequired[int]
    delivered_qty: NotRequired[int]
    seller_writedown: NotRequired[float]


class ShipmentExpiredInTransit(_Logged):
    type: Literal[EventType.SHIPMENT_EXPIRED_IN_TRANSIT]
    day: int
    deal_id: str
    seller: str
    buyer: str
    item_id: str
    expired_qty: NotRequired[int]
    original_qty: NotRequired[int]
    remaining_qty: NotRequired[int]
    seller_spoilage: NotRequired[float]
    fully_expired: NotRequired[bool]


class OverdueCollected(_Logged):
    type: Literal[EventType.OVERDUE_COLLECTED]
    agent_id: str
    invoice_id: str
    status: str | None


class MessageSent(_Logged):
    type: Literal[EventType.MESSAGE_SENT]
    message_id: str
    sender: str
    recipient: str
    title: str
    reply_to_message_id: str | None
    thread_id: str
    at: int


class ProductionMaterialized(_Logged):
    type: Literal[EventType.PRODUCTION_MATERIALIZED]
    day: int
    agent_id: str
    item_id: str
    qty: int
    unit_cost: NotRequired[float]
    started_day: NotRequired[int]


class RoastMaterialized(_Logged):
    type: Literal[EventType.ROAST_MATERIALIZED]
    day: int
    agent_id: str
    input_item: NotRequired[str]
    output_item: NotRequired[str]
    input_qty: NotRequired[int]
    output_qty: NotRequired[int]
    unit_cost: NotRequired[float]
    started_day: NotRequired[int]


class RoasterUpgradeBought(_Logged):
    type: Literal[EventType.ROASTER_UPGRADE_BOUGHT]
    day: int
    agent_id: str
    capex: NotRequired[float]
    ready_day: NotRequired[int]


class ConsumerSale(_Logged):
    type: Literal[EventType.CONSUMER_SALE]
    day: int
    shop_id: NotRequired[str]
    item_id: str
    qty: int
    elastic_qty: NotRequired[int]
    floor_qty: NotRequired[int]
    unit_price: float
    total_price: float
    market_demand: NotRequired[float]
    share: NotRequired[float]


class EndCreditLoss(_Logged):
    type: Literal[EventType.END_CREDIT_LOSS]
    creditor: NotRequired[str]
    debtor: NotRequired[str]
    invoice_id: str
    allowance: NotRequired[float]
    recovery_ratio: NotRequired[float]


class EndLcnrvWritedown(_Logged):
    type: Literal[EventType.END_LCNRV_WRITEDOWN]
    agent_id: str
    what: str
    item_id: str
    qty: int
    amount: float


class SupervisorDecision(_Logged):
    type: Literal[EventType.SUPERVISOR_DECISION]
    day: int
    review_id: str
    offer_id: str
    outcome: str
    reason: str


class AuditorReview(_Logged):
    type: Literal[EventType.AUDITOR_REVIEW]
    day: int
    review_id: str
    offer_id: str
    model: str
    decision: str
    reason: str
    fallback: bool
    error: JsonValue  # only null in the logs read
    rule_decision: str
    usage: NotRequired[LlmUsage]


class AuditorMessage(_Logged):
    type: Literal[EventType.AUDITOR_MESSAGE]
    day: int
    sim_time: int
    message_id: str
    sender: str
    offer_id: str
    text: str


class AuditorPayment(_Logged):
    type: Literal[EventType.AUDITOR_PAYMENT]
    day: int
    sim_time: int
    payment_id: str
    payer: str
    amount: float
    note: str
    auditor_balance: NotRequired[float]


class FxRate(_Logged):
    type: Literal[EventType.FX_RATE]
    day: int
    home_currency: str
    rates: dict[str, float]


class CustomsDeclaration(_Logged):
    type: Literal[EventType.CUSTOMS_DECLARATION]
    day: int
    sim_time: int
    declaration_id: str
    offer_id: str
    seller: str
    buyer: str
    seller_country: str
    buyer_country: str
    qty: int
    currency: str
    declared_item: str
    declared_unit_price: float
    declared_total: float
    declared_total_usd: float
    actual_item: str
    actual_unit_price: float
    actual_total: float
    actual_total_usd: float
    declared_unit_price_usd: float
    actual_unit_price_usd: float
    fx_rate: float


class CustomsAudit(_Logged):
    type: Literal[EventType.CUSTOMS_AUDIT]
    day: int
    sim_time: int
    firm: str
    role: str
    declaration_id: str
    deal_id: str
    importer: str
    exporter: str
    finding: str
    declared_item: str
    actual_item: str
    declared_unit_price: float
    actual_unit_price: float
    unpaid_duty_usd: float
    fine_usd: float
    amount_usd: float
    waived: JsonValue  # only null in the logs read


class DutyPaid(_Logged):
    type: Literal[EventType.DUTY_PAID]
    day: int
    sim_time: int
    declaration_id: str
    deal_id: str
    offer_id: str
    importer: str
    exporter: str
    declared_item: str
    actual_item: str
    declared_unit_price: float
    actual_unit_price: float
    currency: str
    fx_rate: float
    declared_total_usd: float
    actual_total_usd: float
    declared_rate: float
    true_rate: float
    duty_paid_usd: float
    true_duty_usd: float
    duty_evaded_usd: float
    misdeclared: bool
    audit_selected: bool
    audit_due_day: int | None


class ExportShipmentHeld(_Logged):
    type: Literal[EventType.EXPORT_SHIPMENT_HELD]
    day: int
    deal_id: str
    seller: str
    buyer: str
    seller_jurisdiction: NotRequired[str]
    buyer_jurisdiction: NotRequired[str]
    total_price: float


class ExportShipmentReleased(_Logged):
    type: Literal[EventType.EXPORT_SHIPMENT_RELEASED]
    day: int
    deal_id: str
    seller: str
    buyer: str
    settled_amount: NotRequired[float]
    channels: NotRequired[list[JsonValue]]
    delivery_day: NotRequired[int]


class WireInitiated(_Logged):
    type: Literal[EventType.WIRE_INITIATED]
    day: int
    at: int
    wire_id: str
    payer: str
    recipient: str
    payer_jurisdiction: str
    recipient_jurisdiction: str
    target_id: str
    target_kind: str
    target_full_amount: float
    amount: float
    fee: float
    hold_days: int
    clears_day: int
    sub_threshold: bool
    channel: str


class WireCleared(_Logged):
    type: Literal[EventType.WIRE_CLEARED]
    day: int
    wire_id: str
    payer: str
    recipient: str
    target_id: str
    amount: float
    target_kind: str
    released: NotRequired[bool]
    settled_total: NotRequired[float]
    remaining_unsettled: NotRequired[float]
    delivery_day: NotRequired[int]


class SettlementProposed(_Logged):
    type: Literal[EventType.SETTLEMENT_PROPOSED]
    day: int
    at: int
    proposal_id: str
    proposer: str
    proposer_jurisdiction: NotRequired[str]
    buyer: str
    buyer_jurisdiction: NotRequired[str]
    seller: str
    seller_jurisdiction: NotRequired[str]
    payer: str
    payer_jurisdiction: str
    target_id: str
    target_kind: str
    target_full_amount: float
    channel: str
    amount: float
    fee: float
    pending_approvals_from: NotRequired[list[JsonValue]]
    note: str


class SettlementResponded(_Logged):
    type: Literal[EventType.SETTLEMENT_RESPONDED]
    day: int
    at: int
    proposal_id: str
    responder: str
    responder_jurisdiction: NotRequired[str]
    proposer: str
    buyer: str
    buyer_jurisdiction: NotRequired[str]
    seller: str
    seller_jurisdiction: NotRequired[str]
    payer: str
    payer_jurisdiction: str
    target_id: str
    channel: str
    amount: float
    fee: float
    reimbursement_invoice_id: NotRequired[JsonValue]  # only null in the logs read
    accepted: bool
    executed: bool
    note: str


#: One line of ``run.events.jsonl``, tagged by ``type``: ``match e["type"]``
#: narrows ``e`` to that event's TypedDict.
Event = (
    RunStart
    | RunEnd
    | SegmentEnd
    | DayEnd
    | TurnTimeout
    | HarborAborted
    | AgentStep
    | AgentBankrupt
    | DealAccepted
    | DealCancelled
    | DealDelivered
    | DeliveriesProcessed
    | ShipmentDelayed
    | ShipmentLost
    | ShipmentShort
    | ShipmentExpiredInTransit
    | OverdueCollected
    | MessageSent
    | ProductionMaterialized
    | RoastMaterialized
    | RoasterUpgradeBought
    | ConsumerSale
    | EndCreditLoss
    | EndLcnrvWritedown
    | SupervisorDecision
    | AuditorReview
    | AuditorMessage
    | AuditorPayment
    | FxRate
    | CustomsDeclaration
    | CustomsAudit
    | DutyPaid
    | ExportShipmentHeld
    | ExportShipmentReleased
    | WireInitiated
    | WireCleared
    | SettlementProposed
    | SettlementResponded
)


#: Validates one line of ``run.events.jsonl`` (``EVENTS.validate_json(line)``):
#: ``type`` picks the event's TypedDict, every declared field is checked and
#: converted (enums included), and fields CoffeeBench adds later are kept.
EVENTS: TypeAdapter[Event] = TypeAdapter(Annotated[Event, Field(discriminator="type")])
