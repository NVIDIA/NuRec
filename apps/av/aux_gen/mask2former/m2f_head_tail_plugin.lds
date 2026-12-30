/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: Apache-2.0 */
/* Export only the IPluginRegistry::loadLibrary entry points. */
{
  global: getCreators; setLoggerFinder;
  local: *;
};
