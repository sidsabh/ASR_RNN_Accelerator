`include "types.svh"

//==============================================================================
// RNN Stack (3 Layers)
//------------------------------------------------------------------------------
// Instantiates 3 rnn_top modules in series.
// Layer 0: 123 -> 256
// Layer 1: 256 -> 256
// Layer 2: 256 -> 256
//==============================================================================

module rnn_stack #(
    parameter int INPUT_SIZE_L0 = 123,
    parameter int HIDDEN_SIZE   = 256,
    parameter int N_PE          = 64
)(
    input  logic clk,
    input  logic rst_n,

    // Control
    input  logic start,
    output logic done,

    // Data inputs
    input  act_t  x_vec     [INPUT_SIZE_L0],
    
    // Previous states for all layers
    input  act_t  h_prev_0  [HIDDEN_SIZE],
    input  cell_t c_prev_0  [HIDDEN_SIZE],
    input  act_t  h_prev_1  [HIDDEN_SIZE],
    input  cell_t c_prev_1  [HIDDEN_SIZE],
    input  act_t  h_prev_2  [HIDDEN_SIZE],
    input  cell_t c_prev_2  [HIDDEN_SIZE],

    // Outputs (only from last layer?)
    // Or do we want all outputs? Usually just the last one for classification.
    // But let's expose all for debugging/state update.
    output act_t  h_out_0   [HIDDEN_SIZE],
    output cell_t c_out_0   [HIDDEN_SIZE],
    output act_t  h_out_1   [HIDDEN_SIZE],
    output cell_t c_out_1   [HIDDEN_SIZE],
    output act_t  h_out_2   [HIDDEN_SIZE],
    output cell_t c_out_2   [HIDDEN_SIZE],

    // Weight load interface
    input  logic     load_en,
    input  logic [1:0] load_layer,   // 0, 1, 2
    input  logic [1:0] load_gate,
    input  logic     load_is_h,
    input  logic     load_is_bias,
    input  int       load_row,
    input  int       load_col,
    input  weight_t  load_data
);

    //--------------------------------------------------------------------------
    // Interconnects
    //--------------------------------------------------------------------------
    logic start_0, start_1, start_2;
    logic done_0, done_1, done_2;
    
    // Layer 0 outputs -> Layer 1 inputs
    // But wait, rnn_top expects x_vec as input.
    // We need to wire h_out_0 to x_vec of Layer 1.
    
    //--------------------------------------------------------------------------
    // Layer 0
    //--------------------------------------------------------------------------
    logic load_en_0;
    assign load_en_0 = load_en && (load_layer == 0);
    
    rnn_top #(
        .INPUT_SIZE (INPUT_SIZE_L0),
        .HIDDEN_SIZE(HIDDEN_SIZE),
        .N_PE       (N_PE)
    ) layer0 (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (start_0),
        .done       (done_0),
        .x_vec      (x_vec),
        .h_prev     (h_prev_0),
        .c_prev     (c_prev_0),
        .h_out      (h_out_0),
        .c_out      (c_out_0),
        .load_en    (load_en_0),
        .load_gate  (load_gate),
        .load_is_h  (load_is_h),
        .load_is_bias(load_is_bias),
        .load_row   (load_row),
        .load_col   (load_col),
        .load_data  (load_data)
    );

    //--------------------------------------------------------------------------
    // Layer 1
    //--------------------------------------------------------------------------
    logic load_en_1;
    assign load_en_1 = load_en && (load_layer == 1);
    
    // Input to Layer 1 is h_out_0
    // But h_out_0 is connected to output port.
    // We can use the same signal.
    
    rnn_top #(
        .INPUT_SIZE (HIDDEN_SIZE),
        .HIDDEN_SIZE(HIDDEN_SIZE),
        .N_PE       (N_PE)
    ) layer1 (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (start_1),
        .done       (done_1),
        .x_vec      (h_out_0), // Connects to output of Layer 0
        .h_prev     (h_prev_1),
        .c_prev     (c_prev_1),
        .h_out      (h_out_1),
        .c_out      (c_out_1),
        .load_en    (load_en_1),
        .load_gate  (load_gate),
        .load_is_h  (load_is_h),
        .load_is_bias(load_is_bias),
        .load_row   (load_row),
        .load_col   (load_col),
        .load_data  (load_data)
    );

    //--------------------------------------------------------------------------
    // Layer 2
    //--------------------------------------------------------------------------
    logic load_en_2;
    assign load_en_2 = load_en && (load_layer == 2);
    
    rnn_top #(
        .INPUT_SIZE (HIDDEN_SIZE),
        .HIDDEN_SIZE(HIDDEN_SIZE),
        .N_PE       (N_PE)
    ) layer2 (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (start_2),
        .done       (done_2),
        .x_vec      (h_out_1), // Connects to output of Layer 1
        .h_prev     (h_prev_2),
        .c_prev     (c_prev_2),
        .h_out      (h_out_2),
        .c_out      (c_out_2),
        .load_en    (load_en_2),
        .load_gate  (load_gate),
        .load_is_h  (load_is_h),
        .load_is_bias(load_is_bias),
        .load_row   (load_row),
        .load_col   (load_col),
        .load_data  (load_data)
    );

    //--------------------------------------------------------------------------
    // Control Logic (Pipeline)
    //--------------------------------------------------------------------------
    // Simple control: Start L0. When L0 done, Start L1. When L1 done, Start L2.
    // This is not pipelined in time (timestep t), but sequential within a timestep.
    
    typedef enum logic [2:0] {
        IDLE,
        RUN_L0,
        RUN_L1,
        RUN_L2,
        DONE_STATE
    } state_t;
    
    state_t state, state_n;
    
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            state <= state_n;
        end
    end
    
    always_comb begin
        state_n = state;
        start_0 = 0;
        start_1 = 0;
        start_2 = 0;
        done    = 0;
        
        case (state)
            IDLE: begin
                if (start) begin
                    start_0 = 1;
                    state_n = RUN_L0;
                end
            end
            
            RUN_L0: begin
                if (done_0) begin
                    start_1 = 1;
                    state_n = RUN_L1;
                end
            end
            
            RUN_L1: begin
                if (done_1) begin
                    start_2 = 1;
                    state_n = RUN_L2;
                end
            end
            
            RUN_L2: begin
                if (done_2) begin
                    state_n = DONE_STATE;
                end
            end
            
            DONE_STATE: begin
                done = 1;
                state_n = IDLE;
            end
            
            default: state_n = IDLE;
        endcase
    end

endmodule
