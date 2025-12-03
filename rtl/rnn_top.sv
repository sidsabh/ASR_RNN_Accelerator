`include "types.svh"

//==============================================================================
// RNN Top (simulation-friendly, no BRAM)
//------------------------------------------------------------------------------
// - Computes one LSTM timestep for a single layer (no peepholes)
// - Uses an internal PE array to generate gate preactivations
// - Buffers preacts, then streams each hidden element through lstm_cell
// - All weights/biases are loaded via a simple write port before start
//
// Parameters are small by default to keep simulations fast; override as needed.
//==============================================================================
module rnn_top #(
    parameter int INPUT_SIZE  = 4,
    parameter int HIDDEN_SIZE = 4,
    parameter int N_PE        = 2  // Number of parallel PEs
)(
    input  logic clk,
    input  logic rst_n,

    // Control
    input  logic start,          // Pulse to begin one timestep
    output logic done,           // Pulses when h_out/c_out are ready

    // Data inputs (one full vector each)
    input  act_t  x_vec     [INPUT_SIZE],
    input  act_t  h_prev    [HIDDEN_SIZE],
    input  cell_t c_prev    [HIDDEN_SIZE],

    // Outputs (full vectors)
    output act_t  h_out     [HIDDEN_SIZE],
    output cell_t c_out     [HIDDEN_SIZE],

    // Weight/bias load port (write-before-start)
    input  logic     load_en,
    input  logic [1:0] load_gate,    // 0:i, 1:f, 2:o, 3:g
    input  logic     load_is_h,      // 0 -> W_x, 1 -> W_h
    input  logic     load_is_bias,   // 1 -> bias
    input  int       load_row,       // hidden index
    input  int       load_col,       // input/hidden index (ignored for bias)
    input  weight_t  load_data
);

    //--------------------------------------------------------------------------
    // Local constants / helpers
    //--------------------------------------------------------------------------
    localparam int N_GATES   = 4;
    localparam int N_BLOCKS  = (HIDDEN_SIZE + N_PE - 1) / N_PE;

    //--------------------------------------------------------------------------
    // Memories for weights and biases
    //--------------------------------------------------------------------------
    weight_t W_x   [N_GATES][HIDDEN_SIZE][INPUT_SIZE];
    weight_t W_h   [N_GATES][HIDDEN_SIZE][HIDDEN_SIZE];
    weight_t bias  [N_GATES][HIDDEN_SIZE];

    // Load interface
    integer lg, lr, lc;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (lg = 0; lg < N_GATES; lg++) begin
                for (lr = 0; lr < HIDDEN_SIZE; lr++) begin
                    bias[lg][lr] <= '0;
                    for (lc = 0; lc < INPUT_SIZE; lc++) begin
                        W_x[lg][lr][lc] <= '0;
                    end
                    for (lc = 0; lc < HIDDEN_SIZE; lc++) begin
                        W_h[lg][lr][lc] <= '0;
                    end
                end
            end
        end else if (load_en) begin
            if (load_is_bias) begin
                if (load_row < HIDDEN_SIZE)
                    bias[load_gate][load_row] <= load_data;
            end else if (load_is_h) begin
                if (load_row < HIDDEN_SIZE && load_col < HIDDEN_SIZE)
                    W_h[load_gate][load_row][load_col] <= load_data;
            end else begin
                if (load_row < HIDDEN_SIZE && load_col < INPUT_SIZE)
                    W_x[load_gate][load_row][load_col] <= load_data;
            end
        end
    end

    //--------------------------------------------------------------------------
    // PE array connections
    //--------------------------------------------------------------------------
    weight_t pe_weights [N_PE];
    act_t    pe_data;
    logic    pe_clear, pe_enable;
    acc_t    pe_acc   [N_PE];

    pe_array #(
        .N_PE(N_PE)
    ) pe_array_i (
        .clk     (clk),
        .rst_n   (rst_n),
        .enable  (pe_enable),
        .clear   (pe_clear),
        .weights (pe_weights),
        .data    (pe_data),
        .acc_out (pe_acc)
    );

    //--------------------------------------------------------------------------
    // Preactivation buffers (Q22.10)
    //--------------------------------------------------------------------------
    acc_t preact_buf [N_GATES][HIDDEN_SIZE];

    //--------------------------------------------------------------------------
    // LSTM cell instance (element-wise)
    //--------------------------------------------------------------------------
    logic cell_enable;
    acc_t cell_pe_i, cell_pe_f, cell_pe_o, cell_pe_g;
    cell_t cell_c_prev;
    cell_t cell_c_next;
    act_t  cell_h_next;
    logic  cell_valid;

    lstm_cell cell_i (
        .clk    (clk),
        .rst_n  (rst_n),
        .enable (cell_enable),
        .pe_i   (cell_pe_i),
        .pe_f   (cell_pe_f),
        .pe_o   (cell_pe_o),
        .pe_g   (cell_pe_g),
        .c_prev (cell_c_prev),
        .c_next (cell_c_next),
        .h_next (cell_h_next),
        .valid  (cell_valid)
    );

    //--------------------------------------------------------------------------
    // FSM state
    //--------------------------------------------------------------------------
    typedef enum logic [3:0] {
        IDLE,
        CLEAR_ACC,
        MVM_X,
        MVM_H,
        WAIT_FOR_ACC,  // **FIX: Added state to wait one cycle for PE accumulator to settle**
        CAPTURE,
        NEXT_GATE,
        STREAM,
        DONE_STATE
    } state_t;

    state_t state, state_n;

    int gate_idx, gate_idx_n;
    int block_idx, block_idx_n;
    int input_idx, input_idx_n;
    int h_idx, h_idx_n;
    int stream_idx, stream_idx_n;
    int capture_count, capture_count_n;

    // Pending element waiting for cell_valid
    logic pending_valid, pending_valid_n;
    int   pending_idx, pending_idx_n;

    // Control flags
    logic final_block, final_gate;

    //--------------------------------------------------------------------------
    // Combinational control for PE weights/data
    //--------------------------------------------------------------------------
    integer i;
    always_comb begin
        pe_data   = '0;
        for (i = 0; i < N_PE; i++) begin
            pe_weights[i] = '0;
        end

        if (state == MVM_X) begin
            pe_data = (input_idx < INPUT_SIZE) ? x_vec[input_idx] : '0;
            for (i = 0; i < N_PE; i++) begin
                if ((block_idx * N_PE + i) < HIDDEN_SIZE && input_idx < INPUT_SIZE)
                    pe_weights[i] = W_x[gate_idx][block_idx * N_PE + i][input_idx];
            end
        end else if (state == MVM_H) begin
            pe_data = (h_idx < HIDDEN_SIZE) ? h_prev[h_idx] : '0;
            for (i = 0; i < N_PE; i++) begin
                if ((block_idx * N_PE + i) < HIDDEN_SIZE && h_idx < HIDDEN_SIZE)
                    pe_weights[i] = W_h[gate_idx][block_idx * N_PE + i][h_idx];
            end
        end
    end

    assign pe_enable = (state == MVM_X) || (state == MVM_H);
    assign pe_clear  = (state == CLEAR_ACC);

    //--------------------------------------------------------------------------
    // Next-state logic
    //--------------------------------------------------------------------------
    always_comb begin
        state_n         = state;
        gate_idx_n      = gate_idx;
        block_idx_n     = block_idx;
        input_idx_n     = input_idx;
        h_idx_n         = h_idx;
        stream_idx_n    = stream_idx;
        capture_count_n = capture_count;
        pending_valid_n = pending_valid;
        pending_idx_n   = pending_idx;
        final_block     = (block_idx == (N_BLOCKS-1));
        final_gate      = (gate_idx == (N_GATES-1));
        done            = 1'b0;

        case (state)
            IDLE: begin
            if (start) begin
                gate_idx_n  = 0;
                block_idx_n = 0;
                input_idx_n = 0;
                h_idx_n     = 0;
                stream_idx_n    = 0;
                capture_count_n = 0;
                pending_valid_n = 1'b0;
                state_n     = CLEAR_ACC;
            end
            end

            CLEAR_ACC: begin
                input_idx_n = 0;
                h_idx_n     = 0;
                state_n     = MVM_X;
            end

            MVM_X: begin
                if (input_idx == INPUT_SIZE-1) begin
                    h_idx_n = 0;
                    state_n = MVM_H;
                end else begin
                    input_idx_n = input_idx + 1;
                end
            end

            MVM_H: begin
                if (h_idx == HIDDEN_SIZE-1) begin
                    state_n = WAIT_FOR_ACC;
                end else begin
                    h_idx_n = h_idx + 1;
                end
            end

            WAIT_FOR_ACC: begin
                state_n = CAPTURE;
            end

            CAPTURE: begin
                if (final_block) begin
                    if (final_gate) begin
                        stream_idx_n    = 0;
                        capture_count_n = 0;
                        state_n         = STREAM;
                    end else begin
                        gate_idx_n  = gate_idx + 1;
                        block_idx_n = 0;
                        state_n     = CLEAR_ACC;
                    end
                end else begin
                    block_idx_n = block_idx + 1;
                    state_n     = CLEAR_ACC;
                end
            end

            STREAM: begin
                if (capture_count == HIDDEN_SIZE) begin
                    state_n = DONE_STATE;
                end
            end

            DONE_STATE: begin
                done    = 1'b1;
                state_n = IDLE;
            end
            default: state_n = IDLE;
        endcase

        // Latch pending element when we issue a cell_enable pulse
        if (cell_enable) begin
            pending_valid_n = 1'b1;
            pending_idx_n   = stream_idx;
        end
    end

    //--------------------------------------------------------------------------
    // Sequential: state/counters + preact capture + output capture
    //--------------------------------------------------------------------------
    integer j;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= IDLE;
            gate_idx      <= 0;
            block_idx     <= 0;
            input_idx     <= 0;
            h_idx         <= 0;
            stream_idx    <= 0;
            capture_count <= 0;
            pending_valid <= 1'b0;
            pending_idx   <= 0;
            for (j = 0; j < HIDDEN_SIZE; j++) begin
                h_out[j] <= '0;
                c_out[j] <= '0;
            end
        end else begin
            state      <= state_n;
            gate_idx   <= gate_idx_n;
            block_idx  <= block_idx_n;
            input_idx  <= input_idx_n;
            h_idx      <= h_idx_n;
            stream_idx <= stream_idx_n;
            capture_count <= capture_count_n;
            pending_valid <= pending_valid_n;
            pending_idx   <= pending_idx_n;

            // Capture preactivations after accumulation
            if (state == CAPTURE) begin
                for (j = 0; j < N_PE; j++) begin
                    if ((block_idx * N_PE + j) < HIDDEN_SIZE) begin
                        acc_t bias_ext;
                        bias_ext = $signed(acc_t'(bias[gate_idx][block_idx * N_PE + j])) <<< (Q22_10_FRAC_BITS - Q3_5_FRAC_BITS);
                        preact_buf[gate_idx][block_idx * N_PE + j] <= pe_acc[j] + bias_ext;
                    end
                end
            end

            // Capture EPU outputs when valid
            if (cell_valid && pending_valid) begin
                if (pending_idx < HIDDEN_SIZE) begin
                    h_out[pending_idx] <= cell_h_next;
                    c_out[pending_idx] <= cell_c_next;
                end
                capture_count   <= capture_count + 1;
                pending_valid   <= 1'b0;
                stream_idx      <= stream_idx + 1;
            end
        end
    end

    //--------------------------------------------------------------------------
    // Drive LSTM cell inputs during STREAM
    //--------------------------------------------------------------------------
    always_comb begin
        cell_enable = (state == STREAM) && !pending_valid && (stream_idx < HIDDEN_SIZE);
        cell_pe_i   = '0;
        cell_pe_f   = '0;
        cell_pe_o   = '0;
        cell_pe_g   = '0;
        cell_c_prev = '0;

        if (cell_enable) begin
            cell_pe_i   = preact_buf[0][stream_idx];
            cell_pe_f   = preact_buf[1][stream_idx];
            cell_pe_o   = preact_buf[2][stream_idx];
            cell_pe_g   = preact_buf[3][stream_idx];
            cell_c_prev = c_prev[stream_idx];
        end
    end

endmodule