CREATE TABLE IF NOT EXISTS customers (
  customer_id TEXT PRIMARY KEY,
  tenure_months INTEGER NOT NULL CHECK (tenure_months >= 0),
  monthly_fee REAL NOT NULL CHECK (monthly_fee >= 0),
  support_tickets_90d INTEGER NOT NULL CHECK (support_tickets_90d >= 0),
  late_payments_6m INTEGER NOT NULL CHECK (late_payments_6m >= 0),
  contract_type TEXT NOT NULL,
  payment_method TEXT NOT NULL,
  promo_customer INTEGER NOT NULL CHECK (promo_customer IN (0,1)),
  churned INTEGER NOT NULL CHECK (churned IN (0,1))
);
CREATE INDEX IF NOT EXISTS idx_customers_churned ON customers(churned);
CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(contract_type);
