import json
import pkgutil
import jsonschema
import numpy as np
import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.tree_util import tree_map
from functools import partial
from typing import Dict, Union, Any, Optional
from collections import defaultdict


def validate_workspace(workspace: Dict[str, Any]) -> bool:
    """Validate a workspace against ``schemas/workspace.json``.

    Parameters
    ----------
    workspace : dict
        Workspace dictionary, as produced by :class:`~nsbi_common_utils.workspace_builder.WorkspaceBuilder` or written by hand.

    Raises
    ------
    ValueError
        If the workspace does not satisfy the schema; the message lists every violation with its location.

    Returns
    -------
    bool
        ``True`` when the workspace is valid.
    """
    schema_text = pkgutil.get_data("nsbi_common_utils", "schemas/workspace.json")
    if schema_text is None:
        raise FileNotFoundError("could not load workspace schema")
    workspace_schema = json.loads(schema_text)
    errors = sorted(jsonschema.Draft7Validator(workspace_schema).iter_errors(workspace), key=lambda e: list(e.absolute_path))
    if errors:
        details = "\n  - ".join(f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors)
        raise ValueError(f"Workspace does not satisfy the schema {workspace_schema['$id']}:\n  - {details}")
    return True


class sbi_parametric_model:
    """
    Statistical model for semi-parametric Simulation-Based Inference (SBI).

    Defines parameterized expected yields, density ratios, and the negative log-likelihood (NLL) passed to fitting algorithms. Supports both binned and unbinned channels with systematic uncertainties handled via polynomial interpolation / exponential extrapolation (HistFactory strategy 5).

    Two JIT-compiled entry points are built:

    * :meth:`model` — evaluates the negative log-likelihood function for fit.
    * :meth:`model_grad` — evaluates the negative log-likelihood gradient via JAX reverse-mode autodiff.

    Parameters
    ----------
    workspace : dict
        A workspace dictionary following the pyhf-like JSON schema. Must contain ``"measurements"`` and ``"channels"`` keys. Channels may be tagged with ``"type": "binned"`` or ``"type": "unbinned"``.
    measurement_to_fit : str
        Name of the measurement block inside ``workspace["measurements"]`` to use. Selects the parameter of interest (POI) and the list of parameters to fit.

    Attributes
    ----------
    list_parameters : list of str
        Ordered parameter names: POI first, then unconstrained norm factors, then constrained nuisance parameters.
    initial_parameter_values : jnp.ndarray
        Starting values for every parameter, in the same order as ``list_parameters``.
    num_unconstrained_param : int
        Number of leading parameters that are unconstrained (POI + free norm factors).
    expected_hist : jnp.ndarray Binned expected yields evaluated at the initial parameter values.

    See Also
    --------
    nsbi_common_utils.inference.inference : Fits and scans this model.
    """
    def __init__(self,
                 workspace: Dict[Any, Any],
                 measurement_to_fit: str):

        self.workspace                                  = workspace
        # validate_workspace(workspace)
        self.measurements_dict: list[Dict[str, Any]]    = workspace["measurements"]
        for measurement in self.measurements_dict:
            measurement_name = measurement.get("name")
            if measurement_name == measurement_to_fit:
                self.measurement_name                   = measurement_name
                self.poi                                = measurement["config"]["poi"]
                self.measurement_param_dict             = measurement["config"]["parameters"]
                break
        self.param_names = [p['name'] for p in self.workspace['measurements'][0]['config']['parameters']]
        
        self.parameters_in_measurement, \
            self.initial_values_dict                    = self._get_parameters_to_fit()
        
        # List of channels for binned, unbinned and parameter fits
        self.channels_binned                            = self._get_channel_list(type_of_fit="binned")
        self.channels_unbinned                          = self._get_channel_list(type_of_fit="unbinned")
        self.channels_param_unbinned                    = self._get_channel_list(type_of_fit="param_unbinned")
        self.all_channels                               = self.channels_binned + self.channels_unbinned + self.channels_param_unbinned

        # List of all samples and density ratios 
        self.all_samples                                = self._get_sample_list()
        # List of density ratios for param_unbinned fit
        self.all_ratios                                 = self._get_ratio_list()
        
        sorting_order                                   = {"normfactor": 0, "normplusshape": 1}
        self.list_parameters, \
            self.list_parameters_types, \
                self.num_unconstrained_param            = self._get_parameters(sorting_order)

        self.list_syst_normplusshape                    = self._get_list_syst_for_interp() 
        self.list_normfactors, \
            self.norm_sample_map                        = self._get_norm_factors() 

        self.has_normplusshape                          = len(self.list_syst_normplusshape) > 0

        self.initial_parameter_values                   = self._get_param_vec_initial()

        self.index_normparam_map                        = self._make_map_index_norm()

        # Get expected arrays for the different fit types
        self.yield_array_dict                           = self._get_nominal_expected_arrays( type_of_fit = "binned" )
        self.unbinned_total_dict                        = self._get_nominal_expected_arrays( type_of_fit = "unbinned" )
        self.param_unbinned_total_dict, \
            weights_expected, \
            ratios_expected                             = self._get_nominal_expected_arrays( type_of_fit = "param_unbinned" )

        # For param_unbinned, setup weight and ratio arrays for the fit
        # --- fixed, mu-independent per-event data (load once) ---
        if "signal" in weights_expected:                            # if not param_unbinned fit, weights_expected is empty
            # signal population
            self._w_sig   = jnp.asarray(weights_expected["signal"])            # (Ns,)
            self._rs_sig  = jnp.asarray(ratios_expected['signal']["SvsR"])     # r_s on signal events
            self._rb_sig  = jnp.asarray(ratios_expected['signal']["BvsR"])     # r_b on signal events
            # background population
            self._w_bkg   = jnp.asarray(weights_expected["background"])        # (Nb,)
            self._rs_bkg  = jnp.asarray(ratios_expected['background']["SvsR"]) # r_s on background events
            self._rb_bkg  = jnp.asarray(ratios_expected['background']["BvsR"]) # r_b on background events

            # fit knobs - RDS: should come from workspace
            self._mu_prime = 1.0        # Asimov truth (fixed during a scan); 0.0 for expected UL
            self._nbins    = 160          # vary this to find the optimum
            self._hist_temp = None      # soft-hist temperature; None -> auto (fraction of bin width)


        observed_arrays                                 = self._get_observed_arrays()
        self.observed_hist                              = observed_arrays["data_observed"]
        self.observed_rate                              = jnp.sum(observed_arrays["weights_observed"])
        self.weight_arrays_unbinned                     = observed_arrays["weights_observed"]
        self.ratios_array_dict                          = observed_arrays["ratio_observed"]

        self.combined_var_up_binned, \
            self.combined_var_dn_binned                 = self._get_systematic_data( type_of_fit="binned" )
        
        self.combined_var_up_unbinned, \
            self.combined_var_dn_unbinned, \
                self.combined_tot_up_unbinned, \
                    self.combined_tot_dn_unbinned       = self._get_systematic_data( type_of_fit="unbinned" )
        


        self._finalize_to_device()

        # Stack per-process dicts into arrays for vectorized NLL
        # Separating into two functions for two models: model for binned/unbinned and model_hist for param_unbinned
        self._build_stacked_data()
        self._jit_nll_hist, self._jit_val_and_grad_hist = self._build_jit_functions_hist()
        self._jit_nll, self._jit_val_and_grad           = self._build_jit_functions()
        # print(F"initialized sbi_parametric_model")

    def get_model_parameters(self):
        """
        Return parameter names and initial values for fitting.

        The returned order matches the convention expected by :class:`~nsbi_common_utils.inference.inference`: POI at index 0, followed by unconstrained norm factors, then constrained nuisance parameters.

        Returns
        -------
        list_parameters : list of str
            Ordered parameter names.
        initial_parameter_values : jnp.ndarray, shape (n_params,)
            Starting values aligned with ``list_parameters``.
        """
        return self.list_parameters, self.initial_parameter_values
        
    def _make_map_index_norm(self):
        """
        Maps the index of parameter in the parameter vector to norm factor
        """
        dict_index_normfactor = {}
        for normfactor in self.list_normfactors:
            index = self.list_parameters.index( normfactor )
            dict_index_normfactor[normfactor] = index
        return dict_index_normfactor

    def _get_param_vec_initial(self):
        initial_values_vec                     = np.ones((len(self.list_parameters),)) 
        for count, parameter in enumerate(self.list_parameters):
            initial_values_vec[count]           = self.initial_values_dict[parameter]
        return jnp.asarray(initial_values_vec)

    def _get_norm_factors(self) -> Union[list, Dict[str, list]]:
        """Assume same normfactor across channels for now (TO-DO: Add support for normfactor per channel)"""
        dict_sample_normfactors         = {sample_name: [] for sample_name in self.all_samples}
        list_all_norm_factors           = []
        for channel in self.all_channels[:1]:
            channel_index = self._index_of_region(channel_name=channel)
            for sample in self.all_samples:
                sample_index = self._index_of_sample(channel_name=channel, sample_name=sample)
                modifier_list = self.workspace["channels"][channel_index]["samples"][sample_index]["modifiers"]
                for modifier in modifier_list:
                    if modifier["type"] == "normfactor":
                        modifier_name = modifier["name"]
                        if modifier_name not in list_all_norm_factors               : list_all_norm_factors.append(modifier_name)
                        if modifier_name not in dict_sample_normfactors[sample]     : dict_sample_normfactors[sample].append(modifier_name)

        list_all_norm_factors = [p for p in list_all_norm_factors if p in self.param_names]
        dict_sample_normfactors = {key: val for key, val in dict_sample_normfactors.items()
                                    if any(p in self.param_names for p in val)
                                }

        return list_all_norm_factors, dict_sample_normfactors

    def _get_parameters_to_fit(self) -> tuple[list[str], dict[str, float]]:
        """
        Outputs a list of parameters specified by the user for fitting in the workspace
        """
        parameters_to_fit        = []
        initial_value_params     = {}
        for parameters in self.measurement_param_dict:
            parameter_name                              = parameters["name"]
            parameter_init                              = parameters["inits"][0]
            parameters_to_fit.append(parameter_name)
            initial_value_params[parameter_name]        = parameter_init

        return parameters_to_fit, initial_value_params

    def _get_list_syst_for_interp(self):
        """Get the list of subset of systematics that need interpolation."""
        mask_normplusshape  = (np.array(self.list_parameters_types) == "normplusshape")
        list_normplusshape  = np.array(self.list_parameters)[mask_normplusshape].tolist()
        return list_normplusshape

    def _get_channel_list(self, 
                          type_of_fit: Union[str, None] = None) -> list:
        """Get the channel list to be used in the measurement"""
        list_channels = []
        channels: list[Dict[str, Any]] = self.workspace["channels"]
        for channel_dict in channels:

            # jax.debug.print("get_channel_list:  type_of_fit {} ch type {} ch name {}", type_of_fit, channel_dict.get("type"), channel_dict.get("name"))


            if type_of_fit is not None:
                if channel_dict.get("type") != type_of_fit: continue 
            list_channels.append(channel_dict.get("name"))
        return list_channels
    
    def _get_sample_list(self):
        """Get the sample list from the first channel"""
        list_samples = []
        channels: list[Dict[str, Any]] = self.workspace["channels"]
        for channel_dict in channels:
            samples: list[Dict[str, Any]] = channel_dict["samples"]
            for sample_dict in samples:
                list_samples.append(sample_dict.get("name"))
            break
        return list_samples
    
    def _get_ratio_list(self):
        """Get the ratio list from the first sample of the first channel"""
        list_ratios = []
        channels: list[Dict[str, Any]] = self.workspace["channels"]
        for channel_dict in channels:
            samples: list[Dict[str, Any]] = channel_dict["samples"]
            for sample_dict in samples:
                ratios = sample_dict["ratios"]
                for ratio in ratios.keys():
                    list_ratios.append(ratio)
                break
        return list_ratios
    
    def _get_parameters(self, sorting_order):
        """Get a list of all parameters."""
        list_param_names = []
        list_param_types = []
        channels: list[Dict[str, Any]] = self.workspace["channels"]
        for channel_dict in channels:
            samples: list[Dict[str, Any]] = channel_dict["samples"]
            for sample_dict in samples:
                modifiers_list: list[Dict[str, Any]] = sample_dict["modifiers"]
                for modifier in modifiers_list:
                    modifier_name = modifier.get("name")
                    if modifier_name not in self.parameters_in_measurement: continue
                    modifier_type = modifier.get("type")
                    if modifier_name not in list_param_names:
                        list_param_names.append(modifier_name)
                        list_param_types.append(modifier_type)

        indices = np.argsort([sorting_order.get(param_type, 999) for param_type in list_param_types])

        list_param_names = [list_param_names[i] for i in indices]
        list_param_types = [list_param_types[i] for i in indices]

        index_poi       = list_param_names.index(self.poi)
        if index_poi    != 0:
            poi_name = list_param_names.pop(index_poi)
            poi_type = list_param_types.pop(index_poi)

            list_param_names.insert(0, poi_name)
            list_param_types.insert(0, poi_type)

        num_unconstrained_params = 0
        for poi_type_ in list_param_types:
            if poi_type_ != "normfactor":
                break
            num_unconstrained_params += 1

        return list_param_names, list_param_types, num_unconstrained_params
    
    def _calculate_parameterized_yields(self, hist_yields, hist_vars, norm_modifiers):

        nu_tot = 0.0
        
        for process in self.all_samples:
            # This will not work in the general case where model is non-linear in POI, needs modifications (TO-DO)
            nu_tot += norm_modifiers[process] * hist_yields[process] * hist_vars[process]

        return nu_tot
    
    def _calculate_parameterized_ratios(self, nu_nominal, nu_vars, 
                                        ratios, ratio_vars, norm_modifiers):

        dnu_dx = jnp.zeros_like(self.weight_arrays_unbinned) # To-do: Generalize to any dataset, not just nominal

        for process in self.all_samples:
            # jax.debug.print("norm_modifiers variations is {x1}", x1 = norm_modifiers[process])
            dnu_dx += norm_modifiers[process] * nu_vars[process] * nu_nominal[process] * ratios[process] * ratio_vars[process]
            
        return jnp.log( dnu_dx )
    
    def model(self, param_array: Union[np.array, jnp.array, list[float]]):
        """
        High-level API that returns the full negative log-likelihood for a parameter point.

        Computes the combined NLL in all channels defined by the input workspace - unbinned SBI and binned Control and Signal regions. This callable is the function to be passed to :class:`~nsbi_common_utils.inference.inference` as ``model_nll``.

        Parameters
        ----------
        param_array : array-like, shape (n_params,)
            Parameter values in the order defined by :meth:`get_model_parameters`.

        Returns
        -------
        nll : jnp.ndarray, scalar
            The negative log-likelihood value (scalar).
        """
        param_array = jnp.asarray(param_array)
        return self._jit_nll(param_array, self._model_data)

    def model_hist(self, param_array: Union[np.array, jnp.array, list[float]]):
        """
        High-level API that returns the full negative log-likelihood for a parameter point.

        Computes the combined NLL in all channels defined by the input workspace - unbinned SBI and binned Control and Signal regions. This callable is the function to be passed to :class:`~nsbi_common_utils.inference.inference` as ``model_nll``.

        Parameters
        ----------
        param_array : array-like, shape (n_params,)
            Parameter values in the order defined by :meth:`get_model_parameters`.

        Returns
        -------
        nll : jnp.ndarray, scalar
            The negative log-likelihood value (scalar).
        """
        param_array = jnp.asarray(param_array)
        return self._jit_nll_hist(param_array, self._model_data)

    def model_grad(self, param_array: Union[np.array, jnp.array, list[float]]):
        """
        Return the gradient of the NLL with respect to all parameters.

        Uses JAX reverse-mode autodiff (JIT-compiled). Suitable as the
        ``grad`` argument to :class:`iminuit.Minuit`.

        Parameters
        ----------
        param_array : array-like, shape (n_params,)

        Returns
        -------
        grad : np.ndarray, shape (n_params,)
        """
        param_array = jnp.asarray(param_array)
        _, g = self._jit_val_and_grad(param_array, self._model_data)
        return np.asarray(g)

    def model_grad_hist(self, param_array: Union[np.array, jnp.array, list[float]]):
        """
        Return the gradient of the NLL with respect to all parameters.

        Uses JAX reverse-mode autodiff (JIT-compiled). Suitable as the
        ``grad`` argument to :class:`iminuit.Minuit`.

        Parameters
        ----------
        param_array : array-like, shape (n_params,)

        Returns
        -------
        grad : np.ndarray, shape (n_params,)
        """
        param_array = jnp.asarray(param_array)
        _, g = self._jit_val_and_grad_hist(param_array, self._model_data)
        return np.asarray(g)

    
    def _get_nominal_expected_arrays(self, type_of_fit:str):
        """
        Get an array of expected event yields or ratios
        """
        data_expected  = {sample_name : np.array([]) for sample_name in self.all_samples}
        
        # jax.debug.print("get_nominal_expected_arrays type_of_fit {}", type_of_fit)

        # expected weights and ratios will NOT be empty only for param_unbinned
        weights_expected = {}
        ratios_expected = {}
        if type_of_fit   == "binned":
            channels_list       =   self.channels_binned
        elif type_of_fit == "unbinned": 
            channels_list       =   self.channels_unbinned 
        elif type_of_fit == "param_unbinned": 
            channels_list       =   self.channels_param_unbinned 

        for sample_name in self.all_samples:

            for channel_name in channels_list:

                channel_index           = self._index_of_region(channel_name = channel_name)
                sample_index            = self._index_of_sample(channel_name = channel_name,
                                                                sample_name  = sample_name)
                sample_data             = np.array(self.workspace["channels"][channel_index]["samples"][sample_index]["data"])

                data_expected[sample_name]  =   np.append(data_expected[sample_name], sample_data)

                # jax.debug.print("get exp: type_of_fit {} all_ratios {} data_expected {}", type_of_fit, self.all_ratios, data_expected)


                # Read in ratios for each samples in each channel - currenly only one channel should be "param_unbinned". 
                # Only done for channels of type param_unbinned
                if type_of_fit == "param_unbinned" and self.workspace["channels"][channel_index]["type"] == type_of_fit: 
                    for ratio_name in self.all_ratios:
                        sample = self.workspace["channels"][channel_index]["samples"][sample_index]
                        if "ratios" in sample and ratio_name in sample["ratios"]:  # Check that this sample has ratios and the specific one
                            sample_ratio_path = sample["ratios"][ratio_name]
                            sample_ratio_data = np.load(sample_ratio_path, allow_pickle=True)
                            # Add in sample_name if not already there
                            if sample_name not in ratios_expected:
                                ratios_expected[sample_name] = {}
                            # We currently assume that only one channel is "param_unbinned" and save the ratios_expected per sample_name
                            # Raise exception if not true
                            if ratio_name in ratios_expected[sample_name]:
                                raise ValueError(
                                    f"Ratio '{ratio_name}' already found for sample '{sample_name}' current channel is '{channel_name}'"
                                )
                            ratios_expected[sample_name][ratio_name] = sample_ratio_data

                            # print(f"ratios_expected sample {sample_name} ratio {ratio_name} \npath {sample_ratio_path} \ndata {sample_ratio_data}")
                            # jax.debug.print("ratios_expected sample {} ratio {} \ndata", sample_name, ratio_name, sample_ratio_data)
                            # ratios_expected[channel_name][sample_name][ratio_name] = sample_ratio_data

                    # Get expected weights
                    sample_weights_path = sample["weights"]
                    sample_weights_data = np.load(sample_weights_path, allow_pickle=True)
                    weights_expected[sample_name] = sample_weights_data


        # return both data and ratios for param_unbinned
        if type_of_fit == "param_unbinned": 
            return data_expected, weights_expected, ratios_expected

        # otherwise just return data
        return data_expected

    def _get_observed_arrays(self):
        """
        Get an array of observed event yields
        """
        data_list = []
        
        data_list = []
        ratio_observed = {sample: [] for sample in self.all_samples}
        
        weights_observed = np.array([])

        for channel_name in self.all_channels:

            channel_index = self._index_of_region(channel_name=channel_name)

            # ---- collect channel data ----
            channel_data = np.array(
                self.workspace["observations"][channel_index]["data"]
            )
            
            type_of_fit = self.workspace["channels"][channel_index].get("type")

            if type_of_fit == "binned":
                data_list.append(channel_data)

            else: # unbinned
                weights_path = self.workspace["observations"][channel_index]["weights"]
                weights = np.load(weights_path)
                weights_observed = np.append(weights_observed, weights)

                # ---- collect ratios for ALL samples in this channel ----
                # 2. FIX: "ratios" contains a dictionary of paths per sample name
                ratios_dict = self.workspace["observations"][channel_index]["ratios"]

                for sample_name in self.all_samples:
                    # Get the specific path for this sample (e.g., "signal" or "background")
                    sample_ratio_path = ratios_dict[sample_name]
                    sample_ratio_data = np.load(sample_ratio_path, allow_pickle=True)
                    
                    # print(f"Loaded ratio data for sample '{sample_name}' in channel '{channel_name}': shape {sample_ratio_data.shape}")

                    ratio_observed[sample_name].append(sample_ratio_data)

        # ---- final combined results ----
        ratio_observed = {
            k: np.concatenate(v) if len(v) > 0 else np.array([])
            for k, v in ratio_observed.items()
        }

        if data_list:
            data_observed = np.concatenate(data_list)
        else:
            data_observed = np.array([])
            
        return {
            "data_observed": data_observed,
            "ratio_observed": ratio_observed,
            "weights_observed": weights_observed
        }
    
    def _calculate_norm_variations(self, param_vec):
        norm_var = {sample_name: 1.0 for sample_name in self.all_samples}
        for sample, params_sample in self.norm_sample_map.items():  
            # params_sample: list[str]
            for param in params_sample:
                index_param             = self.index_normparam_map[param]
                norm_var[sample]        *= param_vec[index_param]
        return norm_var
    
    def _get_systematic_data(self, type_of_fit: str) -> Dict[str, jnp.ndarray]:
        """
        Builds a rectangular array with (N_syst, N_datapoints) dimensions, where N_datapoints is the number of bins in binned channels and number of events in unbinned channels. 
        Concatenates all binned or all unbinned channels into one big array for array-based computations.

        type_of_fit -> choose if building array for "unbinned" channels or "binned"
        """
        if type_of_fit == "binned":
            base_array_for_size     = self.yield_array_dict[self.all_samples[0]]
            channel_list            = self.channels_binned
        elif type_of_fit == "unbinned":            
            base_array_for_size     = self.ratios_array_dict[self.all_samples[0]]
            base_tot_for_size       = self.unbinned_total_dict[self.all_samples[0]]
            channel_list            = self.channels_unbinned
        elif type_of_fit == "param_unbinned": 
            # TO DO:
            # base_array_for_size     = self.ratios_array_dict[self.all_samples[0]]
            # base_tot_for_size       = self.param_unbinned_total_dict[self.all_samples[0]]
            channel_list            = self.channels_param_unbinned

        combined_var_up             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
                                                             len(base_array_for_size))) for sample_name in self.all_samples}
        combined_var_dn             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
                                                             len(base_array_for_size))) for sample_name in self.all_samples}

        if type_of_fit == "unbinned":
            combined_tot_up             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
                                                                 len(base_tot_for_size))) for sample_name in self.all_samples}
            combined_tot_dn             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
                                                                 len(base_tot_for_size))) for sample_name in self.all_samples}

        # TO DO:
        # if type_of_fit == "param_unbinned":
        #     combined_tot_up             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
        #                                                          len(base_tot_for_size))) for sample_name in self.all_samples}
        #     combined_tot_dn             = {sample_name: np.ones((len(self.list_syst_normplusshape), 
        #                                                          len(base_tot_for_size))) for sample_name in self.all_samples}

        for sample_name in self.all_samples:

            for count, systematic_name in enumerate(self.list_syst_normplusshape):

                var_up_array_syst = np.array([])
                var_dn_array_syst = np.array([])

                if type_of_fit == "unbinned":
                    var_up_tot_syst = np.array([])
                    var_dn_tot_syst = np.array([])

                for channel_name in channel_list:

                    channel_index           = self._index_of_region(channel_name = channel_name)
                    sample_index            = self._index_of_sample(channel_name = channel_name,
                                                                    sample_name  = sample_name)
                    
                    modifier_index          = self._index_of_modifiers(channel_name    = channel_name,
                                                                        sample_name     = sample_name,
                                                                        systematic_name = systematic_name)
                    modifier_dict           = self.workspace["channels"][channel_index]["samples"][sample_index]["modifiers"][modifier_index]

                    if type_of_fit == "binned":
                        var_array_up_channel = modifier_dict["data"]["hi_data"]
                        var_array_dn_channel = modifier_dict["data"]["lo_data"]

                    elif type_of_fit == "unbinned":
                        
                        var_array_up_channel = np.load(modifier_dict["data"]["hi_ratio"])
                        var_total_up_channel = modifier_dict["data"]["hi_data"]

                        var_array_dn_channel = np.load(modifier_dict["data"]["lo_ratio"])
                        var_total_dn_channel = modifier_dict["data"]["lo_data"]

                        var_up_tot_syst       = np.append(var_up_tot_syst, var_total_up_channel)
                        var_dn_tot_syst       = np.append(var_dn_tot_syst, var_total_dn_channel)

                    var_up_array_syst       = np.append(var_up_array_syst, var_array_up_channel)
                    var_dn_array_syst       = np.append(var_dn_array_syst, var_array_dn_channel)

                combined_var_up[sample_name][count] = var_up_array_syst
                combined_var_dn[sample_name][count] = var_dn_array_syst

                if type_of_fit == "unbinned":
                    
                    combined_tot_up[sample_name][count] = var_up_tot_syst
                    combined_tot_dn[sample_name][count] = var_dn_tot_syst

        if type_of_fit == "unbinned":
            return combined_var_up, combined_var_dn, combined_tot_up, combined_tot_dn
            
        return combined_var_up, combined_var_dn

    def _finalize_to_device(self):
        # convert to JAX arrays for JIT compiled function
        self.yield_array_dict           = tree_map(jnp.asarray, self.yield_array_dict)
        self.unbinned_total_dict        = tree_map(jnp.asarray, self.unbinned_total_dict)
        self.ratios_array_dict          = tree_map(jnp.asarray, self.ratios_array_dict)

        self.param_unbinned_total_dict  = tree_map(jnp.asarray, self.param_unbinned_total_dict)
        # self.ratios_expected            = tree_map(jnp.asarray, self.ratios_expected)
        # self.weights_expected           = tree_map(jnp.asarray, self.weights_expected)

        self.combined_var_up_unbinned   = tree_map(jnp.asarray, self.combined_var_up_unbinned)
        self.combined_var_dn_unbinned   = tree_map(jnp.asarray, self.combined_var_dn_unbinned)

        self.combined_tot_up_unbinned   = tree_map(jnp.asarray, self.combined_tot_up_unbinned)
        self.combined_tot_dn_unbinned   = tree_map(jnp.asarray, self.combined_tot_dn_unbinned)

        self.combined_var_up_binned     = tree_map(jnp.asarray, self.combined_var_up_binned)
        self.combined_var_dn_binned     = tree_map(jnp.asarray, self.combined_var_dn_binned)

        self.weight_arrays_unbinned     = jnp.asarray(self.weight_arrays_unbinned)
        # self.weight_arrays_dict         = tree_map(jnp.asarray, self.weight_arrays_dict)
        
        self.observed_rate              = jnp.sum(self.weight_arrays_unbinned)
        # self.observed_rate_dict         = tree_map(jnp.sum, self.weight_arrays_dict)



        
    def _build_stacked_data(self):
        """Stack per-process dicts into arrays and bundle into a single pytree for JIT."""
        samples = self.all_samples

        # Stack nominal data: (n_samples, n_datapoints)
        yield_stacked           = jnp.stack([self.yield_array_dict[s] for s in samples])
        unbinned_total_stacked  = jnp.stack([self.unbinned_total_dict[s] for s in samples])
        ratios_stacked          = jnp.stack([self.ratios_array_dict[s] for s in samples])

        # Stack systematic variations: (n_samples, n_syst, n_datapoints)
        var_up_binned_stacked   = jnp.stack([self.combined_var_up_binned[s] for s in samples])
        var_dn_binned_stacked   = jnp.stack([self.combined_var_dn_binned[s] for s in samples])
        var_up_unbinned_stacked = jnp.stack([self.combined_var_up_unbinned[s] for s in samples])
        var_dn_unbinned_stacked = jnp.stack([self.combined_var_dn_unbinned[s] for s in samples])
        tot_up_unbinned_stacked = jnp.stack([self.combined_tot_up_unbinned[s] for s in samples])
        tot_dn_unbinned_stacked = jnp.stack([self.combined_tot_dn_unbinned[s] for s in samples])

        # Norm-factor mask: (n_samples, n_params) — True where param j is a normfactor for sample i.  prod(where(mask, param_vec, 1)) gives the per-sample multiplicative modifier.
        n_samples = len(samples)
        n_params  = len(self.list_parameters)
        norm_matrix = np.zeros((n_samples, n_params), dtype=bool)
        for i, sample in enumerate(samples):
            if sample in self.norm_sample_map:
                for nf_name in self.norm_sample_map[sample]:
                    j = self.index_normparam_map[nf_name]
                    norm_matrix[i, j] = True

        # Bundle everything into a dict pytree passed as a *dynamic* argument to the JIT-compiled NLL so that arrays are traced as abstract inputs (no constant-folding / memory blow-up).
        self._model_data = {
            'yield':                yield_stacked,
            'unbinned_total':       unbinned_total_stacked,
            'ratios':               ratios_stacked,
            'var_up_binned':        var_up_binned_stacked,
            'var_dn_binned':        var_dn_binned_stacked,
            'var_up_unbinned':      var_up_unbinned_stacked,
            'var_dn_unbinned':      var_dn_unbinned_stacked,
            'tot_up_unbinned':      tot_up_unbinned_stacked,
            'tot_dn_unbinned':      tot_dn_unbinned_stacked,
            'norm_matrix':          jnp.array(norm_matrix),
            'observed_hist':        self.observed_hist,
            'observed_rate':        self.observed_rate,
            'weights':              self.weight_arrays_unbinned,
        }

    def _build_jit_functions_hist(self):
        """
        Create JIT-compiled NLL and value-and-grad functions for discriminant template.
        """
        num_unc  = self.num_unconstrained_param
        has_syst = self.has_normplusshape

        _batched_var = jax.vmap(_calculate_combined_var, in_axes=(None, 0, 0))

        # # signal population
        # w_sig   = self.weights_expected["signal"]            # (Ns,)
        # rs_sig  = self.ratios_expected['signal']["SvsR"]     # r_s on signal events
        # rb_sig  = self.ratios_expected['signal']["BvsR"]     # r_b on signal events
        # # background population
        # w_bkg   = self.weights_expected["background"]        # (Nb,)
        # rs_bkg  = self.ratios_expected['background']["SvsR"] # r_s on background events
        # rb_bkg  = self.ratios_expected['background']["BvsR"] # r_b on background events

        # # total number of expected signal and background
        # nu_s = self.param_unbinned_total_dict['signal']
        # nu_b = self.param_unbinned_total_dict['background']

        # # mu prime is for the Asimov. 
        # # Use μ′=0 for expected upper limits (and the ±1,2σ bands via the Asimov $\sigma_A$), μ′=1 for expected measurement intervals.
        # mu_prime = 1.0

        # # --- fixed, mu-independent per-event data (load once) ---
        # # signal population
        # self._w_sig   = jnp.asarray(weights_signal)                 # (Ns,)
        # self._rs_sig  = jnp.asarray(ratio_sig_SigvsRef)             # r_s on signal events
        # self._rb_sig  = jnp.asarray(ratio_sig_BkgvsRef)             # r_b on signal events
        # # background population
        # self._w_bkg   = jnp.asarray(weights_background)             # (Nb,)
        # self._rs_bkg  = jnp.asarray(ratio_bkg_SigvsRef)            # r_s on background events
        # self._rb_bkg  = jnp.asarray(ratio_bkg_BkgvsRef)            # r_b on background events

        # # fit knobs
        # self._mu_prime = 1.0        # Asimov truth (fixed during a scan); 0.0 for expected UL
        # self._nbins    = 5          # vary this to find the optimum
        # self._hist_temp = None      # soft-hist temperature; None -> auto (fraction of bin width)


        # Soft (differentiable) histogram
        # Each event is softly assigned to bins via differences of sigmoids at the edges. 
        # The sum over bins of each event's soft weights is 1 (including under/overflow), so no weight is lost.
        def soft_histogram(values, edges, weights, temp):
            """
            Differentiable histogram. values (M,), edges (nbins+1,), weights (M,).
            Returns counts (nbins,). Under/overflow folded into first/last bin.
            """
            v = values[:, None]                      # (M, 1)
            e = edges[None, :]                        # (1, nbins+1)
            # cumulative soft assignment: sigmoid((v - edge)/temp) is ~1 if v > edge
            cdf = jax.nn.sigmoid((v - e) / temp)      # (M, nbins+1), decreasing across edges
            # soft membership of bin k = cdf at left edge - cdf at right edge
            membership = cdf[:, :-1] - cdf[:, 1:]     # (M, nbins)
            # fold overflow/underflow into end bins so total membership per event = 1
            # (events below edges[0] -> bin 0; above edges[-1] -> bin -1)
            under = 1.0 - cdf[:, 0]                    # mass below first edge
            over  = cdf[:, -1]                         # mass above last edge
            membership = membership.at[:, 0].add(under)
            membership = membership.at[:, -1].add(over)
            counts = jnp.sum(weights[:, None] * membership, axis=0)   # (nbins,)
            return counts

        # Temperature: if temp is None, pick a fraction of the mean bin width so it's smooth but not over-blurred:
        # Tuning note: smaller frac → sharper (closer to hard bins) but noisier gradients; larger → smoother but blurs the discriminant. 
        # Start at 0.5 and scan it alongside nbins.
        def auto_temp(edges, frac=0.5):
            widths = jnp.diff(edges)
            return frac * jnp.mean(widths)

        # μ-dependent discriminant and quantile edges       
        def discriminant(mu, r_s, r_b):
            nu_s = self.param_unbinned_total_dict['signal']
            nu_b = self.param_unbinned_total_dict['background']
            p_mu = (mu*nu_s*r_s + nu_b*r_b) / (mu*nu_s + nu_b)
            p_1  = (   nu_s*r_s + nu_b*r_b) / (   nu_s + nu_b)
            return p_mu / (p_mu + p_1)

        # (The argsort/interp make edges piecewise-smooth in μ; the soft contents keep the per-bin 
        # counts differentiable, which is what MINOS needs.)
        def weighted_quantile_edges(values, weights, nbins):
            order = jnp.argsort(values)
            v  = values[order]
            cw = jnp.cumsum(weights[order])
            cw = cw / cw[-1]                                  # normalized cumulative weight
            qs = jnp.linspace(0.0, 1.0, nbins + 1)
            edges = jnp.interp(qs, cw, v)                     # equal-signal edges
            # strictly increasing + tiny top bump (earlier fix)
            edges = edges.at[-1].set(jnp.nextafter(edges[-1], jnp.inf))
            return edges

        def weighted_quantile_edges(values, weights, nbins):
            order = jnp.argsort(values)
            v  = values[order]
            cw = jnp.cumsum(weights[order]) 
            cw = cw / cw[-1]
            qs = jnp.linspace(0.0, 1.0, nbins + 1)
            edges = jnp.interp(qs, cw, v)        # no nextafter needed with soft hist
            # enforce strictly increasing edges (differentiable)
            span = jnp.where(edges[-1] > edges[0], edges[-1] - edges[0], 1.0)
            eps  = 1e-6 * span
            edges = edges[0] + jnp.cumsum(jnp.maximum(jnp.diff(edges, prepend=edges[0]), eps))
            return edges

        def edges_at_mu(mu, nbins):
            # quantile edges from the SIGNAL population's discriminant at this mu
            D_sig = discriminant(mu, self._rs_sig, self._rb_sig)
            return weighted_quantile_edges(D_sig, self._w_sig, nbins)
            # D_sig = self.discriminant(mu, self._rs_sig, self._rb_sig)
            # return self.weighted_quantile_edges(D_sig, self._w_sig, nbins)

        # Templates on shared μ-edges (replaces DNN_binned_array)
        def templates_at_mu(mu, edges, temp):
            """Returns S_k, B_k: signal & background population histograms on the SAME mu-edges."""
            D_sig = discriminant(mu, self._rs_sig, self._rb_sig)
            D_bkg = discriminant(mu, self._rs_bkg, self._rb_bkg)
            # D_sig = self.discriminant(mu, self._rs_sig, self._rb_sig)
            # D_bkg = self.discriminant(mu, self._rs_bkg, self._rb_bkg)
            S_k = soft_histogram(D_sig, edges, self._w_sig, temp)
            B_k = soft_histogram(D_bkg, edges, self._w_bkg, temp)
            return S_k, B_k






        # # def histogram_array(a, nbins=50, lo=None, hi=None, weights=None):
        # def histogram_array(a, nbins=5, lo=None, hi=None, weights=None):
        #     a = jnp.asarray(a)
        #     # default to data min/max when not provided
        #     if lo is None:
        #         lo = jnp.min(a)
        #     if hi is None:
        #         hi = jnp.max(a)
        #     hi = jnp.where(hi > lo, hi, lo + 0.1)   # avoid zero-width range

        #     # jax.debug.print("histogram_array nbins {}", nbins)

        #     counts, edges = jnp.histogram(a, bins=nbins, range=(lo, hi), weights=weights)
        #     return counts, edges

        # def histogram_array_oflow(a, lo, hi, nbins=50, weights=None):
        #     a = jnp.asarray(a)
        #     inner = jnp.linspace(lo, hi, nbins + 1)
        #     inner = inner.at[-1].set(jnp.nextafter(hi, jnp.inf))   # tiny bump above hi
        #     edges = jnp.concatenate([jnp.array([-jnp.inf]), inner, jnp.array([jnp.inf])])
        #     counts, _ = jnp.histogram(a, bins=edges, weights=weights)
        #     return counts, edges          # counts[0]=underflow, counts[-1]=overflow



        # def discriminant(mu, r_s, r_b):
        #     # D_mu(x) = p_mu / (p_mu + p_1), the mu-dependent optimal observable
        #     p_mu = (mu * nu_s * r_s + nu_b * r_b) / (mu * nu_s + nu_b)
        #     p_1  = (     nu_s * r_s + nu_b * r_b) / (     nu_s + nu_b)
        #     return p_mu / (p_mu + p_1)

        # def templates_at_mu(mu, edges):
        #     # evaluate the mu-dependent axis on each population's events
        #     D_sig = discriminant(mu, rs_sig, rb_sig)   # signal events' position at this mu
        #     D_bkg = discriminant(mu, rs_bkg, rb_bkg)   # background events' position at this mu

        #     S_k, _ = histogram_array_oflow(D_sig, lo=edges[0], hi=edges[-1],
        #                                 nbins=len(edges)-1, weights=w_sig)
        #     B_k, _ = histogram_array_oflow(D_bkg, lo=edges[0], hi=edges[-1],
        #                                 nbins=len(edges)-1, weights=w_bkg)
        #     return S_k, B_k

        # def weighted_quantile_edges(values, weights, nbins):
        #     order = jnp.argsort(values)
        #     v = values[order]
        #     w = weights[order]
        #     cw = jnp.cumsum(w)
        #     cw = cw / cw[-1]                               # normalized cumulative weight in [0,1]
        #     qs = jnp.linspace(0.0, 1.0, nbins + 1)
        #     inner = jnp.interp(qs, cw, v)                  # edges at equal signal fractions
        #     # ensure strictly increasing + tiny top bump (your earlier fix)
        #     inner = inner.at[-1].set(jnp.nextafter(inner[-1], jnp.inf))
        #     return inner

        # def edges_at_mu(mu, nbins):
        #     D_sig = discriminant(mu, rs_sig, rb_sig)       # axis at this mu, on signal events
        #     return weighted_quantile_edges(D_sig, w_sig, nbins)

            
        # # Build two discriminant histograms for signal and background
        # def DNN_binned_array(mu):

        #     # Loop over Signal vs Ref and Background vs Ref
        #     DNN         = {}
        #     min = 1.
        #     max = 0. 

        #     # total number of expected signal and background
        #     nu_s = self.param_unbinned_total_dict['signal']
        #     nu_b = self.param_unbinned_total_dict['background']

        #     # jax.debug.print("nu_s {} nu_b {}", nu_s, nu_b)

        #     # RDS: not sure if more than one channel will have expected ratios. For the moment, we assume no for the moment
        #     #      If more than one channel has samples with SvsR, BvsR, then one will need to append and concatenate
        #     # for channel in self.channels_param_unbinned:
        #     for sample in self.all_samples:

        #         # RDS: can one generalize the use of "SvsR" and "BvsR"?
        #         r_s  = self.ratios_expected[sample]["SvsR"]
        #         r_b  = self.ratios_expected[sample]["BvsR"]
        #         p_mu   = (1./ (mu * nu_s + nu_b)) * (mu * nu_s * r_s + nu_b * r_b)
        #         p_mu_1 = (1./ (nu_s + nu_b)) * (nu_s * r_s + nu_b * r_b)
        #         DNN[sample]    = p_mu / ( p_mu + p_mu_1 )
        #         min = jnp.minimum(min, jnp.min(DNN[sample]))
        #         max = jnp.maximum(max, jnp.max(DNN[sample]))

        #         # jax.debug.print("sample {} \nr_s {} \nr_b {}", sample, r_s, r_b)
        #         # # jax.debug.print("sample {} \np_mu {} \np_mu_1 {} \nmin/max {},{}", sample, p_mu, p_mu_1, min, max)
        #         # jax.debug.print("sample {} \ndnn {} \nmin/max {},{}", sample, DNN[sample], min, max)

        #     max = jnp.where(max > min + 0.000001, max, min + 0.000001)   # avoid zero-width range
        #     # jax.debug.print("final min/max {},{}, diff {}", min, max, max-min)

        #     # return histograms stacked
        #     hist_signal, _     = histogram_array(DNN["signal"],     lo = min, hi = max, weights = self.weights_expected["signal"])
        #     hist_background, _ = histogram_array(DNN["background"], lo = min, hi = max, weights = self.weights_expected["background"])

        #     hist_stacked = jnp.stack([hist_signal, hist_background], axis=0)   # shape (2, nbins)

        #     # jax.debug.print("\nhist sig {:.3e} bkg {:.3e} \nsums {}, {}", hists_sig, hists_bkg, jnp.sum(hists_sig), , jnp.sum(hists_bkg))


        #     return hist_stacked

        def _nll_pure(param_vec, data):
            param_syst = param_vec[num_unc:]

            # Vector of normalization parameters for this iteration of fit
            norm_mods = jnp.prod(
                jnp.where(data['norm_matrix'], param_vec[None, :], 1.0), axis=1
            )

            if has_syst:
                # per bin systematics for binned - includes shape and normalization ??
                hist_vars_binned = _batched_var(param_syst,
                                           data['var_up_binned'],
                                           data['var_dn_binned'])
                # normalization systematics for unbinned
                hist_vars_unbinned = _batched_var(param_syst,
                                           data['tot_up_unbinned'],
                                           data['tot_dn_unbinned'])
                # shape systematics for unbinned
                ratio_vars  = _batched_var(param_syst,
                                           data['var_up_unbinned'],
                                           data['var_dn_unbinned'])
            else:
                hist_vars_binned = jnp.ones_like(data['yield'])
                hist_vars_unbinned = jnp.ones_like(data['unbinned_total'])
                ratio_vars  = jnp.ones_like(data['ratios'])

            # Vector of expected yields for each sample for binned fits, including systematics. Should be empty if unbinned. (?)
            nu_binned  = jnp.sum(norm_mods[:, None] * data['yield'] * hist_vars_binned,
                                 axis=0)
            # should be zero if unbinned:
            llr_binned = -2.0 * jnp.sum(
                data['observed_hist'] * jnp.log(nu_binned) - nu_binned
            )



            # The saturated-LLR block (inside _nll_pure) — μ′ fixed, no llr_s_min

            # ----- discriminant-template channel -----
            mu     = norm_mods[0]                              # hypothesis (scan point)
            nbins  = self._nbins
            edges  = edges_at_mu(mu, nbins)              # mu-dependent axis
            # edges  = self.edges_at_mu(mu, nbins)              # mu-dependent axis
            temp   = self._hist_temp if self._hist_temp is not None else auto_temp(edges)

            S_k, B_k = templates_at_mu(mu, edges, temp)
            # S_k, B_k = self.templates_at_mu(mu, edges, temp)

            # apply shape/normalization systematics to the BINNED templates if present
            if has_syst:
                # hist_vars_binned must be shaped (nbins,) for this channel; apply to nu
                S_k = S_k * hist_vars_binned_sig   # if you have per-component binned systs
                B_k = B_k * hist_vars_binned_bkg
            # (adapt to however your _batched_var exposes binned variations)

            nu_k = mu              * S_k + B_k                 # expected at hypothesis mu
            n_k  = self._mu_prime  * S_k + B_k                 # FIXED Asimov at truth mu'=1

            safe_nu = jnp.where(nu_k > 0, nu_k, 1.0)
            safe_n  = jnp.where(n_k  > 0, n_k,  1.0)
            term  = n_k * jnp.log(safe_n / safe_nu) - (n_k - nu_k)   # saturated, >=0, 0 at mu=mu'
            llr_s = 2.0 * jnp.sum(jnp.where(nu_k > 0, term, 0.0))

            llr_constraints = jnp.sum(param_syst ** 2)
            llr_total       = llr_binned + llr_s + llr_constraints   # llr_s_min removed
            return llr_total







            # Fix the number of histogram bins
            nbins = 10
            mu = norm_mods[0]
            edges_mu = edges_at_mu(mu, nbins)
            S_k, B_k         = templates_at_mu(mu,      edges_mu)   # hypothesis mu
            nu_k   = mu * S_k + B_k                                 # expected

            # Asimov truth (e.g. mu_prime = 1 for expected sensitivity), re-binned on the SAME mu-edges:
            S_k_p, B_k_p     = templates_at_mu(mu, edges_mu)        # same edges; events are the fixed dataset
            n_k              = mu_prime * S_k_p + B_k_p             # observed Asimov at truth mu'

            safe_nu = jnp.where(nu_k > 0, nu_k, 1.0)
            safe_n  = jnp.where(n_k  > 0, n_k,  1.0)
            term  = n_k * jnp.log(safe_n / safe_nu) - (n_k - nu_k)
            llr_s = 2.0 * jnp.sum(jnp.where(nu_k > 0, term, 0.0))   # >= 0, = 0 at mu = mu_prime

            jax.debug.print("sum S_k = {} (expect ~1100)", jnp.sum(S_k))
            jax.debug.print("sum B_k = {} (expect ~1e6)",  jnp.sum(B_k))
            jax.debug.print("llr_s(mu=mu') = {:.3e} (expect ~0)", llr_s)   # at mu == mu_prime

            # # Build asimov 
            # mu = norm_mods[0]
            # hists_sig_bkg = DNN_binned_array(mu) # μ dependent histograms
            # n_asimov = jnp.sum(hists_sig_bkg, axis=0)             # asimov

            # # jax.debug.print("\nhist sig_bkg  {} \nsums {}", hists_sig_bkg, jnp.sum(hists_sig_bkg))
            # # jax.debug.print("mu {}, \nn_asimov  {}", mu, n_asimov)
            # # with np.printoptions(precision=3, formatter={'float': lambda v: f"{v:.3e}"}):
            # #     jax.debug.print("\nhist sig_bkg {}", hists_sig_bkg)
            # # jax.debug.print("sums {}", jnp.sum(hists_sig_bkg))

            # nu     = jnp.sum(norm_mods[:, None] * hists_sig_bkg, axis=0) # apply normalization factors for signal and background
            # nu_min = n_asimov                                            # as hist_sig + hist_bkg changes with rebinning, we save the minimum to renormalize the nll

            # # jax.debug.print("nu  {}", nu)

            # safe_nu     = jnp.where(nu > 0, nu, 1.0)
            # safe_nu_min = jnp.where(nu_min > 0, nu_min, 1.0)
            # term = n_asimov * jnp.log(safe_nu) - nu
            # term_min = n_asimov * jnp.log(safe_nu_min) - nu_min
            # # jax.debug.print("nu       {}", nu)
            # # jax.debug.print("safe_nu  {}", safe_nu)
            # # jax.debug.print("term     {}", term)
            # llr_s     =  -2.0 * jnp.sum(jnp.where(nu > 0, term, 0.0), axis=0)
            # llr_s_min =  -2.0 * jnp.sum(jnp.where(nu_min > 0, term_min, 0.0), axis=0)

            # # jax.debug.print("llr_s {} llr_s_min {} ", llr_s, llr_s_min)


            llr_constraints = jnp.sum(param_syst ** 2)
            llr_total       = llr_binned + llr_s + llr_constraints 
            # llr_total       = llr_binned + llr_s + llr_constraints - llr_s_min

            # jax.debug.print("mu {} llr tot {} ", mu, llr_total)
            # jax.debug.print("mu {} llr tot {}, binned {} s  {} s_min  {} ",
            #                 mu, llr_total, llr_binned, llr_s, llr_s_min)
            return llr_total

        jit_nll          = jax.jit(_nll_pure)
        jit_val_and_grad = jax.jit(jax.value_and_grad(_nll_pure, argnums=0))

        return jit_nll, jit_val_and_grad


    def _build_jit_functions(self):
        """
        Create JIT-compiled NLL and value-and-grad functions.
        """
        num_unc  = self.num_unconstrained_param
        has_syst = self.has_normplusshape

        _batched_var = jax.vmap(_calculate_combined_var, in_axes=(None, 0, 0))

        def _nll_pure(param_vec, data):

            # systematic parameters
            param_syst = param_vec[num_unc:]

            norm_mods = jnp.prod(
                jnp.where(data['norm_matrix'], param_vec[None, :], 1.0), axis=1
            )

            if has_syst:
                hist_vars_binned = _batched_var(param_syst,
                                           data['var_up_binned'],
                                           data['var_dn_binned'])
                hist_vars_unbinned = _batched_var(param_syst,
                                           data['tot_up_unbinned'],
                                           data['tot_dn_unbinned'])
                ratio_vars  = _batched_var(param_syst,
                                           data['var_up_unbinned'],
                                           data['var_dn_unbinned'])
            else:
                hist_vars_binned = jnp.ones_like(data['yield'])
                hist_vars_unbinned = jnp.ones_like(data['unbinned_total'])
                ratio_vars  = jnp.ones_like(data['ratios'])

            nu_binned  = jnp.sum(norm_mods[:, None] * data['yield'] * hist_vars_binned,
                                 axis=0)
            llr_binned = -2.0 * jnp.sum(
                data['observed_hist'] * jnp.log(nu_binned) - nu_binned
            )

            nu_unbinned = jnp.sum(
                norm_mods[:, None] * data['unbinned_total'] * hist_vars_unbinned,
                axis=0
            )
            llr_rate = -2.0 * jnp.sum(
                data['observed_rate'] * jnp.log(nu_unbinned) - nu_unbinned
            )

            dnu_dx = jnp.sum(
                norm_mods[:, None]
                * hist_vars_unbinned
                * data['unbinned_total']
                * data['ratios']
                * ratio_vars,
                axis=0
            )
            llr_pe = jnp.log(dnu_dx) - jnp.log(nu_unbinned)

            llr_constraints = jnp.sum(param_syst ** 2)
            llr_unbinned    = -2.0 * jnp.sum(data['weights'] * llr_pe, axis=0)
            llr_total = llr_binned + llr_rate + llr_unbinned + llr_constraints
            
            return llr_total

        jit_nll          = jax.jit(_nll_pure)
        jit_val_and_grad = jax.jit(jax.value_and_grad(_nll_pure, argnums=0))

        return jit_nll, jit_val_and_grad

    def _index_of_modifiers(self,
                          channel_name: str,
                          sample_name: str,
                          systematic_name: str) -> Optional[int]:
        """
        Get the index associated with a systematic, in a specific sample of a particular channel
        """
        channel_index                       = self._index_of_region(channel_name)
        sample_index                        = self._index_of_sample(channel_name, sample_name)
        modifiers: list[dict[str, Any]]     = self.workspace["channels"][channel_index]["samples"][sample_index]["modifiers"]
        for count, modifier in enumerate(modifiers):
            if modifier.get("name") == systematic_name:
                return count
        return None

    def _index_of_sample(self, 
                          channel_name: str,
                          sample_name: str) -> Optional[int]:
        """
        Get the index associated with a sample, in a particular channel
        """
        channel_index = self._index_of_region(channel_name)
        samples: list[dict[str, Any]] = self.workspace["channels"][channel_index]["samples"]
        for count, sample in enumerate(samples):
            if sample.get("name") == sample_name:
                return count
        return None

    def _index_of_region(self, channel_name: str) -> Optional[int]:
        """
        Get the index associated with a particular channel in the workspace
        """
        channels: list[dict[str, Any]] = self.workspace["channels"]
        for count, channel in enumerate(channels):
            if channel.get("name") == channel_name:
                return count
        return None

    
@jax.jit
def _poly_interp(tuple_input):
    """
    Sixth-order polynomial interpolation for systematic variations.

    Implements the HistFactory "strategy 5" interpolation used when
    :math:`|\\alpha| \\le 1`. Smoothly connects the upward and downward
    variation multipliers using a degree-6 polynomial in the nuisance
    parameter :math:`\\alpha`.

    Parameters
    ----------
    tuple_input : tuple of (jnp.ndarray, jnp.ndarray, jnp.ndarray)
        ``(alpha, pow_up, pow_down)`` where *alpha* is the nuisance
        parameter value, *pow_up* the upward variation ratio, and
        *pow_down* the downward variation ratio.

    Returns
    -------
    variation : jnp.ndarray
        Multiplicative correction to apply to the nominal prediction.
    """
    alpha, pow_up, pow_down = tuple_input
    
    logHi         = jnp.log(pow_up)
    logLo         = jnp.log(pow_down)
    pow_up_log    = jnp.multiply(pow_up, logHi)
    pow_down_log  = -jnp.multiply(pow_down, logLo)
    pow_up_log2   =  jnp.multiply(pow_up_log, logHi)
    pow_down_log2 = -jnp.multiply(pow_down_log, logLo)

    S0 = (pow_up + pow_down) / 2.0
    A0 = (pow_up - pow_down) / 2.0
    S1 = (pow_up_log  + pow_down_log) / 2.0
    A1 = (pow_up_log  - pow_down_log) / 2.0
    S2 = (pow_up_log2 + pow_down_log2) / 2.0
    A2 = (pow_up_log2 - pow_down_log2) / 2.0

    a1 = ( 15 * A0 -  7 * S1 + A2)      / 8.0
    a2 = (-24 + 24 * S0 -  9 * A1 + S2) / 8.0
    a3 = ( -5 * A0 +  5 * S1 - A2)      / 4.0
    a4 = ( 12 - 12 * S0 +  7 * A1 - S2) / 4.0
    a5 = (  3 * A0 -  3 * S1 + A2)      / 8.0
    a6 = ( -8 +  8 * S0 -  5 * A1 + S2) / 8.0

    return alpha * (a1 + alpha * ( a2 + alpha * ( a3 + alpha * ( a4 + alpha * ( a5 + alpha * a6 ) ) ) ) )

@jax.jit
def _exp_extrap(tuple_input):
    """
    Exponential extrapolation for systematic variations.

    Used when :math:`|\\alpha| > 1` (outside the interpolation region).
    Extrapolates the variation as a power law in :math:`\\alpha`.

    Parameters
    ----------
    tuple_input : tuple of (jnp.ndarray, jnp.ndarray, jnp.ndarray)
        ``(alpha, varUp, varDown)`` where *alpha* is the nuisance
        parameter value, *varUp* the upward variation ratio, and
        *varDown* the downward variation ratio.

    Returns
    -------
    variation : jnp.ndarray
        Multiplicative correction (minus 1) to apply to the nominal
        prediction.

    See Also
    --------
    _poly_interp : Polynomial interpolation for :math:`|\\alpha| \\le 1`.
    """
    alpha, varUp, varDown = tuple_input

    return jnp.where(alpha>1.0, (varUp)**alpha, (varDown)**(-alpha)) - 1.0

@jax.jit
def _calculate_combined_var(param_vec, combined_var_up, combined_var_down):
    """
    Compute the net multiplicative effect of all systematic variations.

    Sequentially applies each nuisance parameter's variation using
    :func:`_poly_interp` (for :math:`|\\alpha| \\le 1`) or
    :func:`_exp_extrap` (for :math:`|\\alpha| > 1`) via ``jax.lax.scan``.

    Parameters
    ----------
    param_vec : jnp.ndarray, shape (n_syst,)
        Values of the constrained nuisance parameters.
    combined_var_up : jnp.ndarray, shape (n_syst, n_datapoints)
        Upward variation ratios for each systematic and data point.
    combined_var_down : jnp.ndarray, shape (n_syst, n_datapoints)
        Downward variation ratios for each systematic and data point.

    Returns
    -------
    combined_var : jnp.ndarray, shape (n_datapoints,)
        Net multiplicative variation factor across all systematics.
    """

    def calculate_variations(carry, param_val):
        
        param, combined_var_up_NP, combined_var_down_NP = param_val
        
        combined_var_array_alpha = carry
    
        # Strategy 5 of RooFit:
        combined_var_array_alpha += combined_var_array_alpha * jax.lax.cond(jnp.abs(param)<=1.0, 
                                                                            _poly_interp, 
                                                                            _exp_extrap, 
                                                                            (param, combined_var_up_NP, combined_var_down_NP))            
        return combined_var_array_alpha, None

    # Prepare loop_tuple for jax.lax.scan 
    loop_tuple = (param_vec, combined_var_up, combined_var_down)

    # Loop over systematic variations to calculate net effect
    combined_var_array, _ = jax.lax.scan(calculate_variations, jnp.ones_like(combined_var_up[0]), loop_tuple)

    return combined_var_array

