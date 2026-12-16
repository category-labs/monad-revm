//! A top-level CREATE whose value exceeds the sender balance still advances the sender nonce.

use monad_revm::{monad_context_with_db, MonadBuilder, MonadCfgEnv, MonadHardfork};
use revm::{
    context::TxEnv,
    database::InMemoryDB,
    primitives::{Address, Bytes, TxKind, U256},
    state::AccountInfo,
    ExecuteEvm,
};
use rstest::rstest;

const SENDER: Address = Address::repeat_byte(0x11);

fn mon(n: u64) -> U256 {
    U256::from(n) * U256::from(10).pow(U256::from(18))
}

fn sender_nonce_after_create(spec: MonadHardfork, balance: U256, value: U256) -> u64 {
    let mut db = InMemoryDB::default();
    db.insert_account_info(SENDER, AccountInfo { balance, ..Default::default() });
    let mut ctx = monad_context_with_db(db).with_cfg(MonadCfgEnv::new_with_spec(spec));
    ctx.block.basefee = 0;
    let mut evm = ctx.build_monad();
    let tx = TxEnv::builder()
        .caller(SENDER)
        .kind(TxKind::Create)
        .data(Bytes::from_static(&[0x00]))
        .value(value)
        .gas_limit(100_000)
        .gas_price(1)
        .build_fill();
    let out = evm.transact(tx).unwrap();
    out.state.get(&SENDER).map(|account| account.info.nonce).unwrap_or(0)
}

#[rstest]
fn unfunded_create_bumps_nonce(
    #[values(
        MonadHardfork::MonadEight,
        MonadHardfork::MonadNine,
        MonadHardfork::MonadTen,
        MonadHardfork::MonadNext
    )]
    spec: MonadHardfork,
) {
    assert_eq!(sender_nonce_after_create(spec, mon(2), mon(5)), 1);
}

#[rstest]
fn funded_create_bumps_nonce_once(
    #[values(
        MonadHardfork::MonadEight,
        MonadHardfork::MonadNine,
        MonadHardfork::MonadTen,
        MonadHardfork::MonadNext
    )]
    spec: MonadHardfork,
) {
    assert_eq!(sender_nonce_after_create(spec, mon(5), mon(2)), 1);
}
