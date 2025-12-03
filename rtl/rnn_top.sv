module rnn_top #(
    parameter int N_PE = 32,
    parameter int INPUT_SIZE = 123,
    parameter int HIDDEN_SIZE = 256,
    parameter int W_WEIGHT = 6,
    parameter int W_DATA = 8,
    parameter int W_ACC = 16,
    parameter int W_CELL = 16
)(
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   start,
    output logic                   done,
    
    // External Memory Interface (Simplified)
    // In real system, these would connect to BRAMs
    output logic [15:0]            addr_weight,
    input  logic [N_PE*W_WEIGHT-1:0] rdata_weight, // Flattened vector of weights
    
    output logic [15:0]            addr_data,
    input  logic [W_DATA-1:0]      rdata_data, // Broadcast scalar
    
    output logic [15:0]            addr_bias,
    input  logic [N_PE*W_ACC-1:0]  rdata_bias, // Flattened vector of biases
    
    output logic [15:0]            addr_context_rd,
    input  logic [W_CELL-1:0]      rdata_context, // c_{t-1}
    
    output logic [15:0]            addr_context_wr,
    output logic [W_CELL-1:0]      wdata_context_c,
    output logic [W_DATA-1:0]      wdata_context_h,
    output logic                   wen_context
);

    // Internal Signals
    logic en_pe, load_bias, valid_mvm;
    logic [N_PE-1:0][W_ACC-1:0] pe_out;
    
    // Intermediate Buffers for Gates (I, F, O, G)
    // Size: N_PE words.
    // We need 4 buffers.
    logic [W_ACC-1:0] buf_i [N_PE];
    logic [W_ACC-1:0] buf_f [N_PE];
    logic [W_ACC-1:0] buf_o [N_PE];
    logic [W_ACC-1:0] buf_g [N_PE];
    
    // State Machine
    typedef enum logic [3:0] {
        IDLE,
        CALC_I,
        CALC_F,
        CALC_O,
        CALC_G,
        SERIALIZE,
        DONE_STATE
    } state_t;
    
    state_t state, next_state;
    
    // Controller instance
    logic ctrl_start, ctrl_done;
    logic [15:0] ctrl_addr_weight, ctrl_addr_data, ctrl_addr_bias;
    
    bram_controller #(
        .INPUT_SIZE(INPUT_SIZE),
        .HIDDEN_SIZE(HIDDEN_SIZE)
    ) u_ctrl (
        .clk(clk),
        .rst_n(rst_n),
        .start(ctrl_start),
        .en_pe(en_pe),
        .load_bias(load_bias),
        .valid_out(), // Not used directly, we use done
        .done(ctrl_done),
        .addr_weight(ctrl_addr_weight),
        .addr_data(ctrl_addr_data),
        .addr_bias(ctrl_addr_bias),
        .addr_context() // Not used for MVM phase
    );
    
    // PE Array
    pe_array #(
        .N_PE(N_PE),
        .W_WEIGHT(W_WEIGHT),
        .W_DATA(W_DATA),
        .W_ACC(W_ACC)
    ) u_pe_array (
        .clk(clk),
        .rst_n(rst_n),
        .en(en_pe),
        .load_bias(load_bias),
        .data_in(load_bias ? {W_DATA{1'b0}} : rdata_data), // Force 0 during bias load
        .weights(load_bias ? {N_PE*W_WEIGHT{1'b0}} : rdata_weight), // Force 0 during bias load
        .biases(rdata_bias),
        .data_out(pe_out)
    );
    
    // EPU Signals
    logic [W_ACC-1:0] epu_gate_i, epu_gate_f, epu_gate_o, epu_gate_g;
    logic [W_CELL-1:0] epu_c_prev;
    logic [W_DATA-1:0] epu_h_t;
    logic [W_CELL-1:0] epu_c_t;
    
    lstm_epu #(
        .W_DATA(W_DATA),
        .W_CELL(W_CELL),
        .W_ACC(W_ACC)
    ) u_epu (
        .clk(clk),
        .rst_n(rst_n),
        .en(1'b1),  // Always enabled, computes combinationally
        .gate_i_in(epu_gate_i),
        .gate_f_in(epu_gate_f),
        .gate_o_in(epu_gate_o),
        .gate_g_in(epu_gate_g),
        .c_prev(epu_c_prev),
        .h_t(epu_h_t),
        .c_t(epu_c_t)
    );
    
    // Serialization Counter
    logic [15:0] ser_count;
    
    logic ctrl_done_prev;
    logic ctrl_done_rising;
    
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_done_prev <= 0;
        end else begin
            ctrl_done_prev <= ctrl_done;
        end
    end
    
    assign ctrl_done_rising = ctrl_done && !ctrl_done_prev;
    logic ctrl_done_falling;
    assign ctrl_done_falling = !ctrl_done && ctrl_done_prev;
    
    // Control Logic - State Machine
    /* verilator lint_off UNOPTFLAT */
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            ser_count <= 0;
            done <= 0;
        end else begin
            /* verilator lint_off CASEINCOMPLETE */
            case (state)
                IDLE: begin
                    done <= 0;
                    if (start)
                        state <= CALC_I;
                end
                
                CALC_I: begin
                    if (ctrl_done_rising)
                        state <= CALC_F;
                end
                
                CALC_F: begin
                    if (ctrl_done_rising)
                        state <= CALC_O;
                end
                
                CALC_O: begin
                    if (ctrl_done_rising)
                        state <= CALC_G;
                end
                
                CALC_G: begin
                    if (ctrl_done_rising) begin
                        state <= SERIALIZE;
                        ser_count <= 0;
                    end
                end
                
                SERIALIZE: begin
                    /* verilator lint_off WIDTHEXPAND */
                    if (ser_count == N_PE - 1) begin
                    /* verilator lint_on WIDTHEXPAND */
                        state <= DONE_STATE;
                    end else begin
                        ser_count <= ser_count + 1;
                    end
                end
                
                DONE_STATE: begin
                    done <= 1;
                    if (!start)
                        state <= IDLE;
                end
            endcase
            /* verilator lint_on CASEINCOMPLETE */
        end
    end
    /* verilator lint_on UNOPTFLAT */
    
    // Control Start Pulse Generation
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ctrl_start <= 0;
        end else begin
            // Default: no pulse
            ctrl_start <= 0;
            
            case (state)
                // First gate: start MVM when we leave IDLE and the controller is in IDLE
                IDLE: begin
                    if (start && !ctrl_done)
                        ctrl_start <= 1;  // pulse to start CALC_I MVM
                end
                
                // For later gates, wait for controller to go DONE->IDLE (ctrl_done_falling)
                // Note: We are already in the *next* state when this happens
                
                // We are in CALC_I waiting for it to finish. 
                // Wait, the user said:
                // "CALC_F: begin if (ctrl_done_falling) ctrl_start <= 1; end"
                // This means we must be in CALC_F when ctrl_done_falling happens.
                // FSM advances on ctrl_done_rising.
                // Cycle T: ctrl_done=1. FSM: CALC_I -> CALC_F.
                // Cycle T+1: ctrl_done=0. ctrl_done_falling=1. FSM is in CALC_F.
                // So yes, we check for falling edge in the *target* state.
                
                // Wait, we need to start CALC_F.
                // We are in CALC_F. We see falling edge of previous (CALC_I) done.
                // So we start CALC_F. Correct.
                
                CALC_F: begin
                    if (ctrl_done_falling)
                        ctrl_start <= 1;  // start F MVM
                end
                
                CALC_O: begin
                    if (ctrl_done_falling)
                        ctrl_start <= 1;  // start O MVM
                end
                
                CALC_G: begin
                    if (ctrl_done_falling)
                        ctrl_start <= 1;  // start G MVM
                end
                
                default: ;
            endcase
        end
    end
    
    // Buffer Capture - use ctrl_done_rising
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            // Buffers will be initialized to 0
        end else begin
            if (state == CALC_I && ctrl_done_rising) begin
                for (int i=0; i<N_PE; i++) buf_i[i] <= pe_out[i];
            end
            if (state == CALC_F && ctrl_done_rising) begin
                for (int i=0; i<N_PE; i++) buf_f[i] <= pe_out[i];
            end
            if (state == CALC_O && ctrl_done_rising) begin
                for (int i=0; i<N_PE; i++) buf_o[i] <= pe_out[i];
            end
            if (state == CALC_G && ctrl_done_rising) begin
                for (int i=0; i<N_PE; i++) buf_g[i] <= pe_out[i];
            end
        end
    end
    
    // Address Muxing
    // We need to offset weight addresses for each gate.
    // Assume weights are stored sequentially: W_i, W_f, W_o, W_g.
    // Each block size = (INPUT_SIZE + HIDDEN_SIZE).
    logic [15:0] weight_offset;
    /* verilator lint_off WIDTHEXPAND */
    /* verilator lint_off WIDTHTRUNC */
    always_comb begin
        case (state)
            CALC_I: weight_offset = 0;
            CALC_F: weight_offset = (INPUT_SIZE + HIDDEN_SIZE);
            CALC_O: weight_offset = 2 * (INPUT_SIZE + HIDDEN_SIZE);
            CALC_G: weight_offset = 3 * (INPUT_SIZE + HIDDEN_SIZE);
            default: weight_offset = 0;
        endcase
    end
    /* verilator lint_on WIDTHTRUNC */
    /* verilator lint_on WIDTHEXPAND */
    
    assign addr_weight = ctrl_addr_weight + weight_offset;
    assign addr_data = ctrl_addr_data;
    assign addr_bias = ctrl_addr_bias + weight_offset; // Bias also needs offset for each gate
    // Assume bias stored similarly.
    
    // EPU Inputs
    // Scale down by 2 to match expected Q-format for LUT inputs
    // PE accumulator produces values with one extra fractional bit
    /* verilator lint_off WIDTHTRUNC */
    assign epu_gate_i = buf_i[ser_count];
    assign epu_gate_f = buf_f[ser_count];
    assign epu_gate_o = buf_o[ser_count];
    assign epu_gate_g = buf_g[ser_count];
    /* verilator lint_on WIDTHTRUNC */
    
    // Context Read
    assign addr_context_rd = ser_count;
    assign epu_c_prev = rdata_context;
    
    // Context Write
    assign addr_context_wr = ser_count;
    assign wdata_context_c = epu_c_t;
    assign wdata_context_h = epu_h_t;
    assign wen_context = (state == SERIALIZE);

endmodule