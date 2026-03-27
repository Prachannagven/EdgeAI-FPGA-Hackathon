# Definitional proc to organize widgets for parameters.
proc init_gui { IPINST } {
  ipgui::add_param $IPINST -name "Component_Name"
  #Adding Page
  set Page_0 [ipgui::add_page $IPINST -name "Page 0"]
  ipgui::add_param $IPINST -name "AUG_DIM" -parent ${Page_0}
  ipgui::add_param $IPINST -name "C" -parent ${Page_0}
  ipgui::add_param $IPINST -name "D_HIDDEN" -parent ${Page_0}
  ipgui::add_param $IPINST -name "D_OUT" -parent ${Page_0}
  ipgui::add_param $IPINST -name "K" -parent ${Page_0}
  ipgui::add_param $IPINST -name "N_PAR" -parent ${Page_0}
  ipgui::add_param $IPINST -name "TCN_BANK_HEX_DIR" -parent ${Page_0}
  ipgui::add_param $IPINST -name "TCN_IN" -parent ${Page_0}
  ipgui::add_param $IPINST -name "T_LEN" -parent ${Page_0}
  ipgui::add_param $IPINST -name "USE_BANKED_TCN_WEIGHT_MEM" -parent ${Page_0}
  ipgui::add_param $IPINST -name "USE_INTERNAL_WEIGHT_MEM" -parent ${Page_0}
  ipgui::add_param $IPINST -name "WEIGHT_HEX_DIR" -parent ${Page_0}


}

proc update_PARAM_VALUE.AUG_DIM { PARAM_VALUE.AUG_DIM } {
	# Procedure called to update AUG_DIM when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.AUG_DIM { PARAM_VALUE.AUG_DIM } {
	# Procedure called to validate AUG_DIM
	return true
}

proc update_PARAM_VALUE.C { PARAM_VALUE.C } {
	# Procedure called to update C when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.C { PARAM_VALUE.C } {
	# Procedure called to validate C
	return true
}

proc update_PARAM_VALUE.D_HIDDEN { PARAM_VALUE.D_HIDDEN } {
	# Procedure called to update D_HIDDEN when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.D_HIDDEN { PARAM_VALUE.D_HIDDEN } {
	# Procedure called to validate D_HIDDEN
	return true
}

proc update_PARAM_VALUE.D_OUT { PARAM_VALUE.D_OUT } {
	# Procedure called to update D_OUT when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.D_OUT { PARAM_VALUE.D_OUT } {
	# Procedure called to validate D_OUT
	return true
}

proc update_PARAM_VALUE.K { PARAM_VALUE.K } {
	# Procedure called to update K when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.K { PARAM_VALUE.K } {
	# Procedure called to validate K
	return true
}

proc update_PARAM_VALUE.N_PAR { PARAM_VALUE.N_PAR } {
	# Procedure called to update N_PAR when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.N_PAR { PARAM_VALUE.N_PAR } {
	# Procedure called to validate N_PAR
	return true
}

proc update_PARAM_VALUE.TCN_BANK_HEX_DIR { PARAM_VALUE.TCN_BANK_HEX_DIR } {
	# Procedure called to update TCN_BANK_HEX_DIR when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.TCN_BANK_HEX_DIR { PARAM_VALUE.TCN_BANK_HEX_DIR } {
	# Procedure called to validate TCN_BANK_HEX_DIR
	return true
}

proc update_PARAM_VALUE.TCN_IN { PARAM_VALUE.TCN_IN } {
	# Procedure called to update TCN_IN when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.TCN_IN { PARAM_VALUE.TCN_IN } {
	# Procedure called to validate TCN_IN
	return true
}

proc update_PARAM_VALUE.T_LEN { PARAM_VALUE.T_LEN } {
	# Procedure called to update T_LEN when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.T_LEN { PARAM_VALUE.T_LEN } {
	# Procedure called to validate T_LEN
	return true
}

proc update_PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM { PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM } {
	# Procedure called to update USE_BANKED_TCN_WEIGHT_MEM when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM { PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM } {
	# Procedure called to validate USE_BANKED_TCN_WEIGHT_MEM
	return true
}

proc update_PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM { PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM } {
	# Procedure called to update USE_INTERNAL_WEIGHT_MEM when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM { PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM } {
	# Procedure called to validate USE_INTERNAL_WEIGHT_MEM
	return true
}

proc update_PARAM_VALUE.WEIGHT_HEX_DIR { PARAM_VALUE.WEIGHT_HEX_DIR } {
	# Procedure called to update WEIGHT_HEX_DIR when any of the dependent parameters in the arguments change
}

proc validate_PARAM_VALUE.WEIGHT_HEX_DIR { PARAM_VALUE.WEIGHT_HEX_DIR } {
	# Procedure called to validate WEIGHT_HEX_DIR
	return true
}


proc update_MODELPARAM_VALUE.TCN_IN { MODELPARAM_VALUE.TCN_IN PARAM_VALUE.TCN_IN } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.TCN_IN}] ${MODELPARAM_VALUE.TCN_IN}
}

proc update_MODELPARAM_VALUE.C { MODELPARAM_VALUE.C PARAM_VALUE.C } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.C}] ${MODELPARAM_VALUE.C}
}

proc update_MODELPARAM_VALUE.K { MODELPARAM_VALUE.K PARAM_VALUE.K } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.K}] ${MODELPARAM_VALUE.K}
}

proc update_MODELPARAM_VALUE.T_LEN { MODELPARAM_VALUE.T_LEN PARAM_VALUE.T_LEN } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.T_LEN}] ${MODELPARAM_VALUE.T_LEN}
}

proc update_MODELPARAM_VALUE.N_PAR { MODELPARAM_VALUE.N_PAR PARAM_VALUE.N_PAR } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.N_PAR}] ${MODELPARAM_VALUE.N_PAR}
}

proc update_MODELPARAM_VALUE.AUG_DIM { MODELPARAM_VALUE.AUG_DIM PARAM_VALUE.AUG_DIM } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.AUG_DIM}] ${MODELPARAM_VALUE.AUG_DIM}
}

proc update_MODELPARAM_VALUE.D_HIDDEN { MODELPARAM_VALUE.D_HIDDEN PARAM_VALUE.D_HIDDEN } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.D_HIDDEN}] ${MODELPARAM_VALUE.D_HIDDEN}
}

proc update_MODELPARAM_VALUE.D_OUT { MODELPARAM_VALUE.D_OUT PARAM_VALUE.D_OUT } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.D_OUT}] ${MODELPARAM_VALUE.D_OUT}
}

proc update_MODELPARAM_VALUE.USE_INTERNAL_WEIGHT_MEM { MODELPARAM_VALUE.USE_INTERNAL_WEIGHT_MEM PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.USE_INTERNAL_WEIGHT_MEM}] ${MODELPARAM_VALUE.USE_INTERNAL_WEIGHT_MEM}
}

proc update_MODELPARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM { MODELPARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM}] ${MODELPARAM_VALUE.USE_BANKED_TCN_WEIGHT_MEM}
}

proc update_MODELPARAM_VALUE.WEIGHT_HEX_DIR { MODELPARAM_VALUE.WEIGHT_HEX_DIR PARAM_VALUE.WEIGHT_HEX_DIR } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.WEIGHT_HEX_DIR}] ${MODELPARAM_VALUE.WEIGHT_HEX_DIR}
}

proc update_MODELPARAM_VALUE.TCN_BANK_HEX_DIR { MODELPARAM_VALUE.TCN_BANK_HEX_DIR PARAM_VALUE.TCN_BANK_HEX_DIR } {
	# Procedure called to set VHDL generic/Verilog parameter value(s) based on TCL parameter value
	set_property value [get_property value ${PARAM_VALUE.TCN_BANK_HEX_DIR}] ${MODELPARAM_VALUE.TCN_BANK_HEX_DIR}
}

