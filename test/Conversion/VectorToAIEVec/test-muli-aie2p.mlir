//===- test-muli-aie2p.mlir ------------------------------------*- MLIR -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// RUN: aie-opt %s --convert-vector-to-aievec="aie-target=aie2p" | FileCheck %s

// The integer multiplies AIE2P has an aievec.mul_elem for, besides the 64-lane
// i16 one in test-native-lanes-aie2p.mlir.

// CHECK-LABEL: func.func @muli_v32i8
// CHECK: %[[P:.*]] = aievec.mul_elem %{{.*}}, %{{.*}} : vector<32xi8>, vector<32xi8>, vector<32xi32>
// CHECK: aievec.srs %[[P]], %{{.*}} : vector<32xi32>, i32, vector<32xi8>
func.func @muli_v32i8(%a: vector<32xi8>, %b: vector<32xi8>) -> vector<32xi8> {
  %0 = arith.muli %a, %b : vector<32xi8>
  return %0 : vector<32xi8>
}

// CHECK-LABEL: func.func @muli_v32i16
// CHECK: %[[P:.*]] = aievec.mul_elem %{{.*}}, %{{.*}} : vector<32xi16>, vector<32xi16>, vector<32xi32>
// CHECK: aievec.srs %[[P]], %{{.*}} : vector<32xi32>, i32, vector<32xi16>
func.func @muli_v32i16(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi16> {
  %0 = arith.muli %a, %b : vector<32xi16>
  return %0 : vector<32xi16>
}

// Also when the product is added: there is no integer aievec.mac_elem.
// CHECK-LABEL: func.func @muli_addi_v16i32
// CHECK: %[[P:.*]] = aievec.mul_elem %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, vector<16xi64>
// CHECK: %[[S:.*]] = aievec.srs %[[P]], %{{.*}} : vector<16xi64>, i32, vector<16xi32>
// CHECK: arith.addi %[[S]], %{{.*}} : vector<16xi32>
func.func @muli_addi_v16i32(%a: vector<16xi32>, %b: vector<16xi32>, %c: vector<16xi32>) -> vector<16xi32> {
  %0 = arith.muli %a, %b : vector<16xi32>
  %1 = arith.addi %0, %c : vector<16xi32>
  return %1 : vector<16xi32>
}

// 32 lanes of i32 are multiplied as two halves,
// CHECK-LABEL: func.func @muli_v32i32
// CHECK-COUNT-2: aievec.mul_elem %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, vector<16xi64>
// CHECK: aievec.concat
// CHECK-NOT: arith.muli
func.func @muli_v32i32(%a: vector<32xi32>, %b: vector<32xi32>) -> vector<32xi32> {
  %0 = arith.muli %a, %b : vector<32xi32>
  return %0 : vector<32xi32>
}

// or as i16 when they are sign-extended from it,
// CHECK-LABEL: func.func @muli_v32i32_sext
// CHECK-SAME: (%[[A:.*]]: vector<32xi16>, %[[B:.*]]: vector<32xi16>)
// CHECK: %[[P:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xi16>, vector<32xi16>, vector<32xi32>
// CHECK: aievec.cast %[[P]] {isResAcc = false} : vector<32xi32>, vector<32xi32>
func.func @muli_v32i32_sext(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extsi %a : vector<32xi16> to vector<32xi32>
  %1 = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %2 = arith.muli %0, %1 : vector<32xi32>
  return %2 : vector<32xi32>
}

// but not when they are zero-extended: aievec.mul_elem is signed.
// CHECK-LABEL: func.func @muli_v32i32_zext
// CHECK-COUNT-2: aievec.mul_elem %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, vector<16xi64>
func.func @muli_v32i32_zext(%a: vector<32xi16>, %b: vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extui %a : vector<32xi16> to vector<32xi32>
  %1 = arith.extui %b : vector<32xi16> to vector<32xi32>
  %2 = arith.muli %0, %1 : vector<32xi32>
  return %2 : vector<32xi32>
}

// CHECK-LABEL: func.func @muli_v32i16_zext
// CHECK: aievec.mul_elem %{{.*}}, %{{.*}} : vector<32xi16>, vector<32xi16>, vector<32xi32>
func.func @muli_v32i16_zext(%a: vector<32xi8>, %b: vector<32xi8>) -> vector<32xi16> {
  %0 = arith.extui %a : vector<32xi8> to vector<32xi16>
  %1 = arith.extui %b : vector<32xi8> to vector<32xi16>
  %2 = arith.muli %0, %1 : vector<32xi16>
  return %2 : vector<32xi16>
}

// An i16 result of operands that are sign-extended from i8 is multiplied as i8,
// CHECK-LABEL: func.func @muli_v32i16_sext
// CHECK-SAME: (%[[A:.*]]: vector<32xi8>, %[[B:.*]]: vector<32xi8>)
// CHECK: %[[P:.*]] = aievec.mul_elem %[[A]], %[[B]] : vector<32xi8>, vector<32xi8>, vector<32xi32>
// CHECK: aievec.srs %[[P]], %{{.*}} : vector<32xi32>, i32, vector<32xi16>
func.func @muli_v32i16_sext(%a: vector<32xi8>, %b: vector<32xi8>) -> vector<32xi16> {
  %0 = arith.extsi %a : vector<32xi8> to vector<32xi16>
  %1 = arith.extsi %b : vector<32xi8> to vector<32xi16>
  %2 = arith.muli %0, %1 : vector<32xi16>
  return %2 : vector<32xi16>
}

// but not when the operands were of different widths.
// CHECK-LABEL: func.func @muli_v32i32_mixed
// CHECK-COUNT-2: aievec.mul_elem %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, vector<16xi64>
func.func @muli_v32i32_mixed(%a: vector<32xi8>, %b: vector<32xi16>) -> vector<32xi32> {
  %0 = arith.extsi %a : vector<32xi8> to vector<32xi32>
  %1 = arith.extsi %b : vector<32xi16> to vector<32xi32>
  %2 = arith.muli %0, %1 : vector<32xi32>
  return %2 : vector<32xi32>
}

// CHECK-LABEL: func.func @muli_v64i32
// CHECK-COUNT-4: aievec.mul_elem %{{.*}}, %{{.*}} : vector<16xi32>, vector<16xi32>, vector<16xi64>
// CHECK-NOT: arith.muli
// CHECK: return
func.func @muli_v64i32(%a: vector<64xi32>, %b: vector<64xi32>) -> vector<64xi32> {
  %0 = arith.muli %a, %b : vector<64xi32>
  return %0 : vector<64xi32>
}

// A multiply AIE2P has no aievec.mul_elem for is left for LLVM.
// CHECK-LABEL: func.func @muli_v16i16
// CHECK: arith.muli %{{.*}}, %{{.*}} : vector<16xi16>
func.func @muli_v16i16(%a: vector<16xi16>, %b: vector<16xi16>) -> vector<16xi16> {
  %0 = arith.muli %a, %b : vector<16xi16>
  return %0 : vector<16xi16>
}
