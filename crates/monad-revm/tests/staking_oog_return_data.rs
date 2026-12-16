//! A staking precompile call that runs out of gas leaves no return data for the caller.

use alloy_sol_types::SolCall;
use monad_revm::{
    monad_context_with_db,
    staking::interface::IMonadStaking::{claimRewardsCall, getEpochCall},
    MonadBuilder, MonadCfgEnv, MonadHardfork,
};
use revm::{
    bytecode::opcode,
    context::TxEnv,
    database::InMemoryDB,
    primitives::{Address, TxKind, U256},
    state::{AccountInfo, Bytecode},
    ExecuteEvm,
};
use rstest::rstest;

const SENDER: Address = Address::repeat_byte(0x11);
const CALLER: Address = Address::repeat_byte(0x22);

/// Calls the staking precompile with 1 gas and stores RETURNDATASIZE in slot 0.
fn caller_code(selector: [u8; 4]) -> Bytecode {
    let mut code = vec![opcode::PUSH4];
    code.extend_from_slice(&selector);
    code.extend_from_slice(&[
        opcode::PUSH1,
        0xe0,
        opcode::SHL,
        opcode::PUSH0,
        opcode::MSTORE, // mem[0..4] = selector
        opcode::PUSH0,  // retSize
        opcode::PUSH0,  // retOffset
        opcode::PUSH1,
        4,             // argsSize
        opcode::PUSH0, // argsOffset
        opcode::PUSH0, // value
        opcode::PUSH2,
        0x10,
        0x00, // staking precompile
        opcode::PUSH1,
        1, // gas
        opcode::CALL,
        opcode::POP,
        opcode::RETURNDATASIZE,
        opcode::PUSH0,
        opcode::SSTORE,
        opcode::STOP,
    ]);
    Bytecode::new_legacy(code.into())
}

#[rstest]
fn out_of_gas_staking_call_has_empty_return_data(
    #[values(
        MonadHardfork::MonadEight,
        MonadHardfork::MonadNine,
        MonadHardfork::MonadTen,
        MonadHardfork::MonadNext
    )]
    spec: MonadHardfork,
    #[values(getEpochCall::SELECTOR, claimRewardsCall::SELECTOR)] selector: [u8; 4],
) {
    let mut db = InMemoryDB::default();
    db.insert_account_info(
        SENDER,
        AccountInfo { balance: U256::from(10).pow(U256::from(20)), ..Default::default() },
    );
    db.insert_account_info(
        CALLER,
        AccountInfo { code: Some(caller_code(selector)), ..Default::default() },
    );
    let mut ctx = monad_context_with_db(db).with_cfg(MonadCfgEnv::new_with_spec(spec));
    ctx.block.basefee = 0;
    let mut evm = ctx.build_monad();
    let tx = TxEnv::builder()
        .caller(SENDER)
        .kind(TxKind::Call(CALLER))
        .gas_limit(1_000_000)
        .gas_price(1)
        .build_fill();
    let out = evm.transact(tx).unwrap();
    assert!(out.result.is_success(), "{spec:?}: {:?}", out.result);
    let returndatasize = out
        .state
        .get(&CALLER)
        .and_then(|account| account.storage.get(&U256::ZERO))
        .map_or(U256::ZERO, |slot| slot.present_value);
    assert_eq!(returndatasize, U256::ZERO, "{spec:?}: RETURNDATASIZE after out-of-gas call");
}
