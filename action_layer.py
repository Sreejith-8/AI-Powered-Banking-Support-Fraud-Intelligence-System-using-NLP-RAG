"""Step 5 - Action layer: next actions (block card, escalate, request documents)."""
from risk_layer import extract_amount

CARD_WORDS = ["card", "debit", "credit", "atm", "pos", "swipe"]
TAKEOVER_WORDS = ["otp", "sim swap", "phishing", "vishing", "hacked", "password",
                  "cvv", "someone called", "claiming to be", "account takeover"]
FIR_WORDS = ["skimming", "multiple", "otp", "sim swap", "phishing", "vishing",
             "stolen", "hacked", "claiming to be", "someone called"]
LEGAL_WORDS = ["legal notice", "ombudsman", "lawyer", "court", "media", "consumer forum"]

DOCUMENTS = {
    "kyc": ["Aadhaar card (mandatory)",
            "PAN card (for transactions above Rs 50,000)",
            "Recent photograph",
            "Additional address proof (enhanced accounts)",
            "Passport and overseas address proof (NRI customers)"],
    "name_mismatch": ["Gazette notification or court affidavit for name correction",
                      "Aadhaar and PAN copies",
                      "Written request for the update"],
    "loan": ["KYC documents (Aadhaar + PAN)", "Last 6-month bank statement",
             "Last 3-month salary slips (salaried) or last 2-year ITR (self-employed)",
             "Signed loan application form"],
    "home_loan_extra": ["Property documents and title deed", "Sale agreement",
                        "NOC from builder/society", "Approved building plan"],
    "restructuring": ["Employment separation letter", "Recent bank statement",
                      "Existing loan account details"],
    "joint_account": ["PAN and Aadhaar of both holders",
                      "Passport-size photographs of both holders"],
}


def has_any(text: str, words: list[str]) -> bool:
    """True if any keyword appears in the lower-cased text."""
    return any(word in text for word in words)


def make_action(code, label, reason, due, policy, priority, documents=None) -> dict:
    """Build one action record (priority 1 = most urgent)."""
    return {"code": code, "label": label, "reason": reason, "due": due,
            "policy": policy, "priority": priority, "documents": documents or []}


def choose_escalation(text: str, intent: str, risk_level: str, amount: float,
                      fraud_case: bool) -> dict:
    """Pick the handling level using the escalation matrix (Refund Policy Section 5)."""
    if has_any(text, LEGAL_WORDS):
        return {"level": "Grievance Redressal Officer",
                "reason": "legal / ombudsman / media mention",
                "policy": "Refund & Dispute Policy 5.4"}
    if amount > 100_000:
        return {"level": "Nodal Officer", "reason": f"amount Rs {amount:,.0f} above Rs 1,00,000",
                "policy": "Refund & Dispute Policy 5.3"}
    if fraud_case and risk_level == "High":
        return {"level": "Fraud Risk Team", "reason": "high-risk fraud case, notify within 1 hour",
                "policy": "Fraud Handling Policy 6.3"}
    if risk_level == "High" or amount >= 10_000 or (fraud_case and risk_level == "Medium"):
        return {"level": "Senior Agent", "reason": "high/medium risk or amount of Rs 10,000+",
                "policy": "Fraud Handling Policy 5; Refund Policy 5.2"}
    return {"level": "Frontline Agent", "reason": "standard handling",
            "policy": "Refund & Dispute Policy 5.1"}


def fraud_actions(text: str, risk_level: str, amount: float) -> list[dict]:
    """Actions for fraud / unauthorized transaction cases."""
    actions = []
    if risk_level == "High":
        actions += [
            make_action("BLOCK_CARD", "Block card / all payment instruments",
                        "high-risk fraud: block immediately", "within 30 minutes",
                        "Fraud Handling Policy 4.2, 6.1", 1),
            make_action("RESET_CREDENTIALS", "Reset net banking and mobile banking credentials",
                        "mandatory for high-risk cases", "immediately",
                        "Fraud Handling Policy 6.2", 1),
            make_action("NOTIFY_FRAUD_TEAM", "Notify fraud risk team",
                        "mandatory for high-risk cases", "within 1 hour",
                        "Fraud Handling Policy 6.3", 1),
        ]
        if has_any(text, TAKEOVER_WORDS):
            actions.append(make_action("SUSPEND_ACCESS", "Suspend account access temporarily",
                                       "possible phishing / SIM swap / account takeover",
                                       "immediately", "Fraud Handling Policy 5", 1))
        if has_any(text, ["skimming", "multiple", "stolen", "lost my card"]):
            actions.append(make_action("DISPATCH_NEW_CARD", "Dispatch a replacement card",
                                       "card may be compromised", "after block",
                                       "Fraud Handling Policy 5", 2))
        if has_any(text, CARD_WORDS):
            actions.append(make_action("CHARGEBACK", "Initiate chargeback with acquiring bank",
                                       "card fraud", "within 24 hours",
                                       "Fraud Handling Policy 6.6", 2))
        if has_any(text, FIR_WORDS):
            actions.append(make_action("ADVISE_FIR", "Advise customer to file an FIR",
                                       "phishing / skimming / repeated fraud", "same day",
                                       "Fraud Handling Policy 5", 2))
        if amount > 500_000:
            actions.append(make_action("FILE_SAR", "File SAR with FIU-IND",
                                       f"amount Rs {amount:,.0f} above Rs 5 lakh", "per FIU rules",
                                       "Fraud Handling Policy 6.4", 2))
        if amount > 10_000_000:
            actions.append(make_action("REPORT_RBI", "Report case to RBI",
                                       "amount above Rs 1 crore", "within 24 hours",
                                       "Fraud Handling Policy 9.2", 1))
        actions.append(make_action("PRESERVE_LOGS", "Preserve logs and transaction records",
                                   "mandatory retention", "retain 7 years",
                                   "Fraud Handling Policy 6.5", 3))
    if risk_level in ("High", "Medium") and has_any(text, ["transaction", "debited", "transfer",
                                                           "didn't make", "did not make"]):
        actions.append(make_action("RAISE_DISPUTE", "Raise dispute and consider provisional credit",
                                   "unauthorized transaction reported",
                                   "provisional credit within 10 working days",
                                   "Fraud Handling Policy 4.3", 2))
    actions.append(make_action("SEND_ACKNOWLEDGEMENT", "Send complaint reference number and update every 7 days",
                               "customer communication standard", "within 1 working hour",
                               "Fraud Handling Policy 8.1-8.3", 2))
    actions.append(make_action("WARN_CUSTOMER", "Remind customer: the bank never asks for OTP, PIN or CVV",
                               "prevent further compromise", "in the reply",
                               "Fraud Handling Policy 8.4", 3))
    return actions


def kyc_actions(text: str) -> list[dict]:
    """Actions for KYC cases: request documents, V-CIP, status checks."""
    actions = []
    if has_any(text, ["mismatch", "don't match", "does not match", "name"]):
        actions += [
            make_action("REQUEST_DOCUMENTS", "Request name-correction documents",
                        "name mismatch between Aadhaar and bank records", "at branch visit",
                        "KYC Policy 2.1, 7.2", 2, DOCUMENTS["name_mismatch"]),
            make_action("BRANCH_VISIT", "Guide customer to a branch", "physical verification needed",
                        "within 5 working days", "KYC Policy 7.2", 2)]
    elif has_any(text, ["video", "v-cip", "vcip", "liveness"]):
        actions += [
            make_action("RESEND_VCIP", "Re-send video KYC link with tips (light, network, clear Aadhaar)",
                        "video KYC attempt failed", "same day", "KYC Policy 5", 2),
            make_action("BRANCH_VISIT", "Offer branch visit as fallback", "if V-CIP keeps failing",
                        "if it fails again", "KYC Policy 5", 3)]
    elif has_any(text, ["restricted", "pending", "freeze", "frozen", "blocked"]):
        actions += [
            make_action("CHECK_KYC_STATUS", "Check status of submitted KYC documents",
                        "account restricted while KYC pending", "now",
                        "KYC Policy 6", 2),
            make_action("ESCALATE_IF_PENDING", "Escalate for priority processing if pending beyond 48 hours",
                        "conditional escalation", "after 48 hours", "KYC Policy 6.1", 2)]
    elif has_any(text, ["how often", "update", "refresh", "expire", "renew"]):
        actions.append(make_action("SEND_REMINDER", "Share KYC review schedule and set a reminder",
                                   "periodic KYC review", "now", "KYC Policy 4", 3))
    else:
        actions.append(make_action("REQUEST_DOCUMENTS", "Share KYC document checklist",
                                   "documents required for KYC", "now", "KYC Policy 2.1", 2,
                                   DOCUMENTS["kyc"]))
    return actions


def loan_actions(text: str) -> list[dict]:
    """Actions for loan cases."""
    if has_any(text, ["lost my job", "emi", "moratorium", "restructur"]):
        return [
            make_action("RESTRUCTURING_REQUEST", "Initiate EMI restructuring / moratorium request",
                        "customer facing income loss", "within 2 working days",
                        "Loan Processing Policy - restructuring", 1),
            make_action("REQUEST_DOCUMENTS", "Request employment separation letter",
                        "needed to evaluate restructuring", "at branch visit",
                        "Loan Processing Policy - restructuring", 2, DOCUMENTS["restructuring"]),
            make_action("CONNECT_RM", "Connect customer to relationship manager",
                        "sensitive financial hardship", "within 1 working day", "Loan Processing Policy", 2)]
    if has_any(text, ["reject", "declin"]):
        return [make_action("SHARE_REJECTION_REASONS", "Share rejection reasons and improvement steps",
                            "rejection letter due within 3 working days", "within 3 working days",
                            "Loan Processing Policy 6", 2)]
    if has_any(text, ["foreclos", "prepay", "pre-pay", "close my loan"]):
        return [make_action("CALCULATE_OUTSTANDING", "Calculate outstanding amount and process foreclosure",
                            "foreclosure request", "now", "Loan Processing Policy 7", 2)]
    if has_any(text, ["cibil", "eligib", "credit score", "minimum income"]):
        return [make_action("SHARE_ELIGIBILITY", "Share eligibility criteria and credit-improvement tips",
                            "eligibility question", "now", "Loan Processing Policy 2", 3)]
    documents = list(DOCUMENTS["loan"])
    if "home" in text:
        documents += DOCUMENTS["home_loan_extra"]
    return [make_action("REQUEST_DOCUMENTS", "Share document checklist and processing timeline",
                        "loan application / status query", "now",
                        "Loan Processing Policy 3, 4", 2, documents)]


def general_actions(text: str) -> list[dict]:
    """Actions for account-access and other general cases."""
    if has_any(text, ["locked", "login", "log in", "password", "ipin", "net banking"]):
        return [make_action("GUIDE_IPIN_RESET", "Guide through IPIN reset (ATM, IVR or branch)",
                            "account access problem", "now", "Account Access Policy", 3)]
    if has_any(text, ["salary", "not credited", "neft", "rtgs"]):
        return [make_action("TRACE_NEFT", "Advise HR check first, then trace the NEFT/RTGS transaction",
                            "credit delay", "within 2 working days", "Refund & Dispute Policy 6.3", 3)]
    if has_any(text, ["refund", "duplicate", "charged twice", "failed", "atm", "dispute", "reversal"]):
        return [make_action("RAISE_DISPUTE", "Raise dispute / check auto-reversal status",
                            "failed or duplicate transaction", "UPI/IMPS reversal by T+1",
                            "Refund & Dispute Policy 2, 3", 2)]
    if "joint" in text and "account" in text:
        return [
            make_action("REQUEST_DOCUMENTS", "Share joint-account document checklist",
                        "account opening", "at branch visit", "Account Opening Policy", 3,
                        DOCUMENTS["joint_account"]),
            make_action("BRANCH_VISIT", "Guide both holders to a branch", "both must be present",
                        "1-2 working days", "Account Opening Policy", 3)]
    return [make_action("SHARE_INFO", "Answer from policy and close if resolved",
                        "routine enquiry", "now", "Standard operations", 3)]


def suggest_actions(query: str, nlp: dict, risk: dict, ctx: dict | None = None) -> dict:
    """Combine intent + risk + retrieved cases into the next-action plan."""
    text = query.lower()
    intent, level = nlp["intent"], risk["risk_level"]
    amount = risk.get("amount_detected") or extract_amount(query)
    fraud_case = intent == "Fraud" or (level == "High" and has_any(text, TAKEOVER_WORDS))

    if fraud_case:
        actions = fraud_actions(text, level, amount)
    elif intent == "KYC":
        actions = kyc_actions(text)
    elif intent == "Loan":
        actions = loan_actions(text)
    else:
        actions = general_actions(text)

    escalation = choose_escalation(text, intent, level, amount, fraud_case)
    actions.sort(key=lambda a: a["priority"])
    documents = [d for a in actions for d in a["documents"]]

    case_action = None
    if ctx:
        best = next((c for c in ctx.get("cases", []) if c["score"] >= 0.45), None)
        if best:
            case_action = f"{best['suggested_action']} (case {best['id']}, score {best['score']})"

    return {"escalation": escalation, "escalate": escalation["level"] != "Frontline Agent",
            "actions": actions, "documents": documents, "similar_case_action": case_action,
            "requires_human_approval": True}


def print_actions(result: dict) -> None:
    """Readable console view of an action plan."""
    esc = result["escalation"]
    print(f"ESCALATE TO: {esc['level']}  ({esc['reason']})")
    for a in result["actions"]:
        print(f"  P{a['priority']} {a['code']:22} {a['label']}  [{a['due']}]")
    if result["documents"]:
        print("  DOCUMENTS:", "; ".join(result["documents"]))
    if result["similar_case_action"]:
        print("  SIMILAR CASE SAYS:", result["similar_case_action"])
