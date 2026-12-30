// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Structured error category raised by shape, rank, axis, or trace checks.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  ShapeMismatch(String)
  RankMismatch(String)
  InvalidAxis(String)
  NonDifferentiable(String)
  UnsupportedPrimitive(String)
  TraceEscape(String)
  InvalidArgument(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    ShapeMismatch(m) => logger.write_string("ShapeMismatch(\{m})")
    RankMismatch(m) => logger.write_string("RankMismatch(\{m})")
    InvalidAxis(m) => logger.write_string("InvalidAxis(\{m})")
    NonDifferentiable(m) => logger.write_string("NonDifferentiable(\{m})")
    UnsupportedPrimitive(m) => logger.write_string("UnsupportedPrimitive(\{m})")
    TraceEscape(m) => logger.write_string("TraceEscape(\{m})")
    InvalidArgument(m) => logger.write_string("InvalidArgument(\{m})")
  }
}

///|
/// Classifies `Refused` errors into `@moonward.ErrorClass`.
pub fn Refused::error_class(self : Refused) -> @moonward.ErrorClass {
  match self {
    ShapeMismatch(_)
    | RankMismatch(_)
    | InvalidAxis(_)
    | NonDifferentiable(_)
    | UnsupportedPrimitive(_)
    | InvalidArgument(_) => @moonward.Refused
    TraceEscape(_) => @moonward.Broken
  }
}

///|
pub impl @moonward.ErrorClassified for Refused with fn error_class(self) {
  Refused::error_class(self)
}

///|
/// Numeric element types supported by `Tensor`, including OCP Microscaling MX formats.
#derive(Eq, @debug.Debug)
pub(all) enum DType {
  F64
  F32
  F16
  Bf16
  F8E4M3
  F8E5M2
  MxFp8E4M3
  MxFp8E5M2
  MxFp6E3M2
  MxFp4E2M1
  I32
  Bool
  C64
  C128
}

///|
/// Returns true when this `DType` represents an OCP Microscaling MX block format.
pub fn DType::is_mx(self : DType) -> Bool {
  match self {
    MxFp8E4M3 | MxFp8E5M2 | MxFp6E3M2 | MxFp4E2M1 => true
    _ => false
  }
}

///|
/// Maps an OCP MX `DType` to the corresponding `@fp.MxFormat`.
pub fn DType::to_mx_format(self : DType) -> @fp.MxFormat? {
  match self {
    MxFp8E4M3 => Some(@fp.MxFp8E4M3)
    MxFp8E5M2 => Some(@fp.MxFp8E5M2)
    MxFp6E3M2 => Some(@fp.MxFp6E3M2)
    MxFp4E2M1 => Some(@fp.MxFp4E2M1)
    _ => None
  }
}

///|
/// Converts `DType` to the underlying `@moonvec.DType` (MX formats map to F32 storage).
pub fn DType::to_vec(self : DType) -> @moonvec.DType {
  match self {
    F64 => @moonvec.F64
    F32 | MxFp8E4M3 | MxFp8E5M2 | MxFp6E3M2 | MxFp4E2M1 => @moonvec.F32
    F16 => @moonvec.F16
    Bf16 => @moonvec.Bf16
    F8E4M3 => @moonvec.F8E4M3
    F8E5M2 => @moonvec.F8E5M2
    I32 => @moonvec.I32
    Bool => @moonvec.Bool
    C64 => @moonvec.C64
    C128 => @moonvec.C128
  }
}

///|
/// Converts `@moonvec.DType` to `DType`.
pub fn DType::from_vec(dt : @moonvec.DType) -> DType {
  match dt {
    @moonvec.F32 => F32
    @moonvec.F16 => F16
    @moonvec.Bf16 => Bf16
    @moonvec.F8E4M3 => F8E4M3
    @moonvec.F8E5M2 => F8E5M2
    @moonvec.I32 => I32
    @moonvec.Bool => Bool
    @moonvec.C64 => C64
    @moonvec.C128 => C128
    _ => F64
  }
}
