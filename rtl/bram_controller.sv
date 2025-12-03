module bram_controller #(
    parameter int ADDR_WIDTH = 16,
    parameter int INPUT_SIZE = 123,
    parameter int HIDDEN_SIZE = 256
)(
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   start,
    
    // Control signals
    output logic                   en_pe,       // Enable PE accumulation
    output logic                   load_bias,   // Load bias (first cycle of MVM)
    output logic                   valid_out,   // Output valid (MVM done)
    output logic                   done,        // All processing done
    
    // Memory Addresses
    output logic [ADDR_WIDTH-1:0]  addr_weight,
    output logic [ADDR_WIDTH-1:0]  addr_data,   // For x_t and h_{t-1}
    output logic [ADDR_WIDTH-1:0]  addr_bias,
    output logic [ADDR_WIDTH-1:0]  addr_context // For c_{t-1} read / c_t write
);

    // State Machine
    typedef enum logic [2:0] {
        IDLE,
        LOAD_BIAS,
        COMPUTE_X,
        COMPUTE_H,
        READ_CONTEXT,
        DRAIN_PIPELINE,
        DONE
    } state_t;
    
    state_t state, next_state;
    
    logic [15:0] count;
    logic [15:0] step_count; // Time steps? For now assume single step processing or controlled by top
    
    // Counters
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            count <= '0;
        end else begin
            state <= next_state;
            if (state != next_state) count <= '0;
            else count <= count + 1;
        end
    end
    
    always_comb begin
        next_state = state;
        en_pe = 0;
        load_bias = 0;
        valid_out = 0;
        done = 0;
        
        addr_weight = '0;
        addr_data = '0;
        addr_bias = '0;
        addr_context = '0;
        
        /* verilator lint_off CASEINCOMPLETE */
        case (state)
            IDLE: begin
                if (start) next_state = LOAD_BIAS;
            end
            
            LOAD_BIAS: begin
                load_bias = 1;
                en_pe = 1; // PE loads bias
                addr_bias = 0; // Base address
                next_state = COMPUTE_X;
            end
            
            COMPUTE_X: begin
                en_pe = 1;
                // Pipeline fix: LOAD_BIAS prefetched addr 0.
                // Here we start requesting from addr 1.
                addr_data = count + 1; 
                addr_weight = count + 1;
                /* verilator lint_off WIDTHEXPAND */
                // Loop runs for INPUT_SIZE - 1 cycles (requests 1..INPUT_SIZE-1)
                if (count >= INPUT_SIZE - 2) begin
                    next_state = COMPUTE_H;
                end
                /* verilator lint_on WIDTHEXPAND */
            end
            
            COMPUTE_H: begin
                en_pe = 1;
                /* verilator lint_off WIDTHEXPAND */
                /* verilator lint_off WIDTHTRUNC */
                // Prefetch from COMPUTE_X transition handles the first element of H?
                // Last req in COMPUTE_X was INPUT_SIZE-1.
                // First req here should be INPUT_SIZE.
                // count starts at 0.
                addr_data = INPUT_SIZE + count; 
                addr_weight = INPUT_SIZE + count;
                if (count >= HIDDEN_SIZE - 1) begin
                    next_state = DRAIN_PIPELINE;
                end
                /* verilator lint_on WIDTHTRUNC */
                /* verilator lint_on WIDTHEXPAND */
            end

            DRAIN_PIPELINE: begin
                // Capture the last accumulation from COMPUTE_H
                en_pe = 1;
                next_state = READ_CONTEXT;
            end
            
            READ_CONTEXT: begin
                // Wait for EPU to process?
                // EPU needs c_{t-1}.
                // We assume data is ready.
                valid_out = 1; // Signal to Top/EPU that MVM is done
                next_state = DONE; // For single step demo
            end
            
            DONE: begin
                done = 1;
                next_state = IDLE;  // Always return to IDLE
            end
        endcase
        /* verilator lint_on CASEINCOMPLETE */
    end

endmodule
